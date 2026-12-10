use super::{
    Arc, CommandSpec, Document, ENDS_PREVIEW, EngineError, Node, NodeId, PREVIEW_READ_ONLY, Result, Session, Value, bad, board, branches, cmd,
    components, events, find_command, guard, library, normalize, params, textpreview,
};

/// Whether a command, or a batch wrapping one, passes a file as Base64 `data`: an import, or a
/// capture to compare with the design.
fn command_carries_import_bytes(id: &str, params: &Value) -> bool {
    match id {
        "file.import" | "image.replace" | "inspect.compare" => params::get(params, "data").is_some(),
        "command.batch" => params.get("commands").and_then(Value::as_array).is_some_and(|commands| {
            commands.iter().any(|c| {
                c.get("command").and_then(Value::as_str).zip(c.get("params")).is_some_and(|(id, params)| command_carries_import_bytes(id, params))
            })
        }),
        _ => false,
    }
}

/// The layers `check_finite_geometry` looks at: only those the command added or changed. The diff
/// skips what the two versions share, so the check costs about the size of the edit, not of the
/// document (#1672).
pub(crate) fn finite_check_candidates(doc: &Document, before: &Document) -> Vec<NodeId> {
    doc.changed_ids(before, usize::MAX).unwrap_or_default()
}

/// Whether command `id` (`history`: it edits the document) keeps a waiting vector edit click's
/// point first (`Session::settle_click`): an edit, a file command, a version command (a preview
/// shows another document and drops the open edit) or a change of edit mode. Queries and view
/// changes leave the click waiting, so a double-click there can still select the island. An
/// automatic checkpoint waits for the click instead (`version.autosave` defers itself).
fn settles_click(history: bool, id: &str) -> bool {
    const QUERIES: &[&str] = &["vector.edit.state", "vector.edit.bounds", "version.list", "version.compare", "version.autosave"];
    !QUERIES.contains(&id) && (history || ["file.", "version.", "vector.edit."].iter().any(|p| id.starts_with(p)))
}

impl Session {
    /// Append a live event with the active document's identity (nothing without one). Inside a
    /// [`Session::grouped`] call the event is buffered and committed only when the group succeeds.
    fn record_event(&mut self, kind: &str, data: Value) {
        let (document, path) = match self.ds() {
            Ok(d) => (d.doc.name.clone(), d.path.clone()),
            Err(_) => (String::new(), None),
        };
        if self.group_depth > 0 {
            self.pending_events.push((kind.to_string(), document, path, data));
        } else {
            self.events.push(kind, &document, path.as_deref(), data);
        }
    }

    /// Restore the batch context an inner command had at entry when it panicked.
    pub(crate) fn restore_after_internal_error(&mut self, group_depth: usize, pending_events: usize) {
        self.group_depth = group_depth;
        self.pending_events.truncate(pending_events);
    }

    /// Commit events buffered by a successful group.
    pub(super) fn flush_pending_events(&mut self) {
        let pending = std::mem::take(&mut self.pending_events);
        for (kind, document, path, data) in pending {
            self.events.push(&kind, &document, path.as_deref(), data);
        }
    }

    /// Who is acting on the session right now: the human user, or an identified agent session.
    pub fn current_actor(&self) -> crate::ActorId {
        match (&self.agent_session, &self.agent) {
            (Some(sid), _) if !sid.is_empty() => crate::ActorId::Agent(sid.clone()),
            (_, Some(name)) => crate::ActorId::Agent(name.clone()),
            _ => crate::ActorId::Human,
        }
    }

    /// Saved human selection and page while an agent's isolated context is swapped in.
    pub fn enter_agent_context(&mut self, session_id: Option<&str>) -> Option<(String, u64, Vec<NodeId>, NodeId)> {
        let sid = session_id.filter(|s| !s.is_empty())?;
        let ds = self.ds_mut().ok()?;
        let uid = ds.uid;
        let human_sel = std::mem::take(&mut ds.selection);
        let human_page = ds.page;
        ds.selection = ds.agent_selections.remove(sid).unwrap_or_default();
        ds.clean_selection();
        if let Some(p) = ds.agent_pages.get(sid).copied().filter(|p| ds.doc.pages.contains(p) && !ds.doc.is_divider(*p)) {
            ds.page = p;
        }
        Some((sid.to_string(), uid, human_sel, human_page))
    }

    /// Save the agent's updated `(selection, page)` back to its isolated slot and restore the
    /// human's selection and page (cleaning deleted nodes and active edit targets safely).
    pub fn leave_agent_context(&mut self, saved: Option<(String, u64, Vec<NodeId>, NodeId)>) {
        let Some((sid, uid, human_sel, human_page)) = saved else { return };
        let Some(ds) = self.docs.iter_mut().find(|d| d.uid == uid) else { return };
        let agent_sel = std::mem::replace(&mut ds.selection, human_sel);
        let restored_page =
            if ds.doc.pages.contains(&human_page) && !ds.doc.is_divider(human_page) { human_page } else { ds.doc.first_page().unwrap_or(ds.page) };
        let agent_page = std::mem::replace(&mut ds.page, restored_page);
        ds.clean_selection();
        if ds.text_edit.as_ref().is_some_and(|te| !ds.doc.contains(te.id)) {
            ds.text_edit = None;
        }
        if ds.vector_edit.as_ref().is_some_and(|ve| !ds.doc.contains(ve.id)) {
            ds.vector_edit = None;
        }
        // Cap stored agent contexts per document so disconnected clients cannot grow maps unboundedly.
        if ds.agent_selections.len() >= 64 && !ds.agent_selections.contains_key(&sid) {
            ds.agent_selections.clear();
            ds.agent_pages.clear();
        }
        ds.agent_selections.insert(sid.clone(), agent_sel);
        ds.agent_pages.insert(sid, agent_page);
    }

    /// Run `f` with `session_id`'s isolated `(selection, page)` swapped into the active document,
    /// then save the agent's updated `(selection, page)` and restore the human's view and selection.
    pub fn with_agent_context<T>(&mut self, session_id: Option<&str>, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = self.enter_agent_context(session_id);
        let out = f(self);
        self.leave_agent_context(saved);
        out
    }

    /// [`Session::execute`] for an AI agent named `agent` (the client's name; empty when it gave
    /// none), or for the user (`None`): the comments it makes are signed with the agent's name and
    /// marked as an agent's, and the app shows where it works ([`Session::agent_presence_at`]).
    pub fn execute_as(&mut self, agent: Option<&str>, id: &str, params: &Value) -> Result<Value> {
        self.execute_as_session(agent, None, id, params)
    }

    /// [`Session::execute_as`] scoped to a distinct `session_id` (one per MCP connection): isolates
    /// the agent's selection and active page from the user's canvas while recording presence and
    /// applying follow mode against the user's actual view.
    pub fn execute_as_session(&mut self, agent: Option<&str>, session_id: Option<&str>, id: &str, params: &Value) -> Result<Value> {
        // A view moved, or an agent gone, since the last command ends following it.
        self.agent_follow_check(web_time::Instant::now());
        let was_agent = std::mem::replace(&mut self.agent, agent.map(cmd::comment::agent_author));
        let was_session = std::mem::replace(&mut self.agent_session, session_id.filter(|s| !s.is_empty()).map(str::to_string));
        let r = self.with_agent_context(session_id, |s| {
            let before = agent.and_then(|_| s.agent_before());
            let r = s.execute(id, params);
            if agent.is_some() {
                s.note_agent_presence(before);
            }
            r
        });
        if agent.is_some() {
            self.agent_follow_apply();
        }
        self.agent_session = was_session;
        self.agent = was_agent;
        r
    }

    /// Run a command by id. Mutations become one undo step; a failure or panic leaves the document
    /// as it was.
    pub fn execute(&mut self, id: &str, params: &Value) -> Result<Value> {
        let spec = find_command(id).ok_or_else(|| EngineError::UnknownCommand(id.to_string()))?;
        crate::cmd::refuse_unknown_params(id, params)?;
        // A disk refresh manages its own saved baselines and skips busy/live documents. Running
        // edit bookkeeping here would end previews, normalise replacements and mark them dirty.
        if id == "file.refresh" {
            return guard::run(id, || (spec.run)(self, params));
        }
        if settles_click(spec.history, id) {
            self.settle_click()?;
        }
        board::refuse_on_board(self, id)?;
        // Revert replaces the document's uid: refuse before ending previews or syncing branches.
        if id == "file.revert" && self.live().doc_uid.is_some() {
            return Err(EngineError::Disabled(id.into(), "leave the live session before reverting to the saved file".into()));
        }
        branches::sync(self);
        self.apply_view_prefs();
        if textpreview::COMMANDS.contains(&id) {
            // A live preview is no edit: no undo step, normalisation or rollback here.
            let r = guard::run(id, || (spec.run)(self, params));
            if r.is_err() {
                textpreview::end(self);
            }
            return r;
        }
        // Every other command acts on the document itself, not on a live text preview.
        textpreview::end(self);
        if ENDS_PREVIEW.contains(&id)
            && (!matches!(id, "file.save" | "file.saveAs") || cmd::file::save_ends_preview(self, id, params))
            && let Ok(ds) = self.ds_mut()
        {
            ds.end_preview();
        }
        let before = self.ds().ok().map(|d| (d.doc.clone(), d.selection.clone(), d.page, d.uid));
        // Cut and copy write the clipboard before a later check can refuse the command.
        let clipboard_before = self.clipboard.clone();
        // A failed command must not count a document selection made by a nested batch.
        let selection_revision_before = self.document_selection_revision;
        // An inner command of a batch can panic while the outer group is still open; remember the
        // context so the panic does not clear the group's buffered events.
        let group_depth_before = self.group_depth;
        let pending_events_before = self.pending_events.len();
        let result = guard::run(id, || (spec.run)(self, params))
            .and_then(|v| self.check_instance_structure(id, &before).map(|()| v))
            .and_then(|v| self.check_preview(id, &before).map(|()| v))
            .and_then(|v| self.check_live_access(id, &before).map(|()| v))
            .and_then(|v| self.check_finite_geometry(id, &before).map(|()| v))
            // Normalising is part of the command: a panic in it rolls the edit back too (#1085).
            .and_then(|mut v| {
                guard::run(id, || {
                    self.normalize_edit(spec, &before, &mut v);
                    Ok(v)
                })
            });
        match &result {
            Ok(_) => {
                let tab_before = before.as_ref().map(|b| b.3);
                self.after_command(spec, params, before);
                self.apply_view_prefs();
                // A deleted widget or a closed file takes its timers with it.
                crate::widgets::prune_timers(self);
                // A command that selected something else or went elsewhere ends the way back.
                self.drop_stale_return_point(tab_before);
                // A save brought in from another app (`image.syncEdits`) or an AI agent's call is
                // not the user's last command to repeat with Cmd/Ctrl+D.
                if spec.history && id != "edit.repeat" && id != "image.syncEdits" && self.agent.is_none() {
                    self.last_command = Some((id.to_string(), params.clone()));
                }
                // Imported bytes already live in the document, and a capture is only read: a
                // Base64 copy in the log would stay for the whole session.
                if !command_carries_import_bytes(id, params) {
                    self.journal.push((id.to_string(), params.clone()));
                    if self.journal.len() > 5000 {
                        self.journal.drain(..1000);
                    }
                }
            }
            Err(_) => {
                // Roll back any partial edit — also during an interaction, where `before` is the
                // interaction's last valid preview: restore it and leave the gesture itself (its
                // own snapshot) alone.
                if let Some((doc, sel, page, uid)) = before
                    && let Some(ds) = self.docs.iter_mut().find(|d| d.uid == uid)
                {
                    ds.doc = doc;
                    ds.selection = sel;
                    ds.page = page;
                }
                self.clipboard = clipboard_before;
                self.document_selection_revision = selection_revision_before;
            }
        }
        self.after_comment_command(id, params, &result, group_depth_before, pending_events_before);
        result
    }

    /// Record the live event a successful mutating `comment.*` command makes. A panic caught by the
    /// guard can leave a group's event buffer open: restore the depth and buffer it had when the
    /// command started (`group_depth`, `pending_events`), not the whole session's.
    fn after_comment_command(&mut self, id: &str, params: &Value, result: &Result<Value>, group_depth: usize, pending_events: usize) {
        match result {
            Ok(v) => {
                if let Some(kind) = events::comment_event_kind(id) {
                    let comment_id = v.get("id").and_then(Value::as_u64).or_else(|| params.get("id").and_then(params::id_of).map(|n| n.0));
                    self.record_event(
                        kind,
                        serde_json::json!({"command": id, "commentId": comment_id, "reply": v.get("reply").cloned().unwrap_or(Value::Null)}),
                    );
                }
            }
            Err(EngineError::Internal { .. }) => self.restore_after_internal_error(group_depth, pending_events),
            Err(_) => {}
        }
    }

    /// A version shown in place of the document is read-only: refuse an edit (it is rolled back).
    fn check_preview(&self, id: &str, before: &Option<(Arc<Document>, Vec<NodeId>, NodeId, u64)>) -> Result<()> {
        let Some((bdoc, _, _, uid)) = before else { return Ok(()) };
        let Some(ds) = self.docs.iter().find(|d| d.uid == *uid) else { return Ok(()) };
        if ds.preview.is_none() || Arc::ptr_eq(&ds.doc, bdoc) || id == "version.preview" {
            return Ok(());
        }
        Err(EngineError::Disabled(id.to_string(), PREVIEW_READ_ONLY.into()))
    }

    /// A layer's position and size stay finite: infinity and NaN are written as `null`, so a file
    /// holding them saves but can't be reopened. Refuse such an edit (it is rolled back).
    fn check_finite_geometry(&self, id: &str, before: &Option<(Arc<Document>, Vec<NodeId>, NodeId, u64)>) -> Result<()> {
        let Some((bdoc, _, _, uid)) = before else { return Ok(()) };
        let Some(ds) = self.docs.iter().find(|d| d.uid == *uid) else { return Ok(()) };
        if Arc::ptr_eq(&ds.doc, bdoc) {
            return Ok(());
        }
        let broken = |n: &Node| !(n.transform.as_coeffs().iter().all(|c| c.is_finite()) && n.width.is_finite() && n.height.is_finite());
        let untouched = |n: &Node| bdoc.node_arc(n.id).zip(ds.doc.node_arc(n.id)).is_some_and(|(a, b)| Arc::ptr_eq(a, b));
        match finite_check_candidates(&ds.doc, bdoc).iter().filter_map(|i| ds.doc.node(*i)).find(|n| broken(n) && !untouched(n)) {
            Some(n) => Err(bad(id, format!("\"{}\" would get a position or size beyond the number range", n.name))),
            None => Ok(()),
        }
    }

    /// A live session's document you may only view (or that is on its way to a server) is
    /// read-only: refuse an edit (it is rolled back). With a comment link, one that changes only
    /// comment threads goes through.
    fn check_live_access(&self, id: &str, before: &Option<(Arc<Document>, Vec<NodeId>, NodeId, u64)>) -> Result<()> {
        let Some((bdoc, _, _, uid)) = before else { return Ok(()) };
        let Some(ds) = self.docs.iter().find(|d| d.uid == *uid) else { return Ok(()) };
        match self.live_read_only(*uid) {
            Some(why) if !Arc::ptr_eq(&ds.doc, bdoc) && !self.live_comment_edit(*uid, &ds.doc) => {
                Err(EngineError::Disabled(id.to_string(), why.into()))
            }
            _ => Ok(()),
        }
    }

    /// Instances can't gain, lose or reorder layers, nor move, resize or re-constrain the layers in
    /// them, library copies are read-only and components can't contain their own instances: refuse
    /// such an edit (it is rolled back).
    pub(crate) fn check_instance_structure(&self, id: &str, before: &Option<(Arc<Document>, Vec<NodeId>, NodeId, u64)>) -> Result<()> {
        let Some((bdoc, _, _, uid)) = before else { return Ok(()) };
        let Some(ds) = self.docs.iter().find(|d| d.uid == *uid) else { return Ok(()) };
        if Arc::ptr_eq(&ds.doc, bdoc) {
            return Ok(());
        }
        // "Repeat" runs the repeated command.
        let effective = match (&self.last_command, id) {
            (Some((last, _)), "edit.repeat") => last.as_str(),
            _ => id,
        };
        library::check_read_only(effective, bdoc, &ds.doc)
            .and_then(|()| components::check_structure_edit(bdoc, &ds.doc))
            .and_then(|()| components::check_override_edit(bdoc, &ds.doc))
            .and_then(|()| components::check_component_cycles(bdoc, &ds.doc))
            .map_err(|m| EngineError::Disabled(id.to_string(), m))
    }

    /// Normalise what a command changed in the document it ran on (text boxes, groups, instances,
    /// auto layout…).
    fn normalize_edit(&mut self, spec: &CommandSpec, before: &Option<(Arc<Document>, Vec<NodeId>, NodeId, u64)>, result: &mut Value) {
        let Some((bdoc, _, _, uid)) = before else { return };
        let deletes = spec.id == "edit.delete" || (spec.id == "edit.repeat" && self.last_command.as_ref().is_some_and(|(id, _)| id == "edit.delete"));
        let Some(ds) = self.docs.iter_mut().find(|d| d.uid == *uid) else { return };
        // Saving may adopt the chosen filename as the document title, and exiting a version
        // preview only restores the already-normalised document; normalising either again would
        // detach it from the saved baseline.
        if !Arc::ptr_eq(&ds.doc, bdoc) && !matches!(spec.id, "file.save" | "file.saveAs" | "version.exitPreview") {
            normalize(ds.doc_mut(), bdoc);
            if deletes {
                cmd::edit::report_orphaned_instances(result, bdoc, &ds.doc);
            }
        }
    }

    /// Bookkeeping after a successful command (normalised already): push undo, bump revision.
    fn after_command(&mut self, spec: &CommandSpec, params: &Value, before: Option<(Arc<Document>, Vec<NodeId>, NodeId, u64)>) {
        // A tape drag in a document this command took away from the screen ends there.
        self.tape_follow_document();
        // Count executed commands, including nested ones; scanning input JSON cannot account for failures.
        if Self::command_shows_document(spec.id, params) {
            self.document_selection_revision = self.document_selection_revision.wrapping_add(1);
        }
        let Some((bdoc, bsel, bpage, uid)) = before else {
            if let Ok(ds) = self.ds_mut() {
                ds.revision += 1;
            }
            return;
        };
        let Some(ds) = self.docs.iter_mut().find(|d| d.uid == uid) else { return };
        let edit = !Arc::ptr_eq(&ds.doc, &bdoc) && ds.interaction.is_none();
        ds.clean_selection();
        ds.revision += 1;
        // A table cell picked with a click lasts only while the selection stays put.
        if ds.selection != bsel {
            self.tool.table_cell = None;
        }
        if edit {
            self.record(uid, spec.history.then_some(spec.label), bdoc, bsel, bpage);
        }
    }

    /// Record an edit of document `uid` (it was `before`, shown with `selection` on `page`) as one
    /// undo step called `label` (`None`: not undoable). On a live session's document the edit is
    /// synced and the step is the user's own ([`live`]); otherwise it is a snapshot of `before`.
    pub(crate) fn record(&mut self, uid: u64, label: Option<&str>, before: Arc<Document>, selection: Vec<NodeId>, page: NodeId) {
        if self.live_doc(uid) {
            return self.live_edit(uid, label);
        }
        let grouped = self.group_depth > 0;
        let actor = self.current_actor();
        if let (Some(label), Some(ds)) = (label, self.docs.iter_mut().find(|d| d.uid == uid)) {
            let after = ds.doc.clone();
            // A group becomes one step at its end: its edits add to the step it already pushed,
            // so a long batch keeps one snapshot, not one per edit (#1099).
            if grouped && ds.history.group_step == Some(ds.history.undo.len()) {
                if let Some(last) = ds.history.undo.last_mut() {
                    last.after = Some(after);
                }
                ds.history.clear_redo(&actor);
                return;
            }
            ds.push_undo(actor, label, before, after, selection, page);
            if grouped {
                ds.history.group_step = Some(ds.history.undo.len());
            }
        }
    }
}

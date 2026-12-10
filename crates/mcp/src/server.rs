//! JSON-RPC 2.0 framing and the MCP lifecycle / tools / resources / prompts methods.

use std::io::{BufRead, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use figcraft_engine::file_access::{Roots, confined};

use serde_json::{Value, json};

use crate::backend::Backend;
use crate::prompts;
use crate::resources;
use crate::tools::{DOCUMENT_TOOLS, call_tool, tool_definitions};

/// The MCP revision we implement.
pub const PROTOCOL_VERSION: &str = "2025-06-18";
/// Revisions we also accept from clients.
pub const SUPPORTED_VERSIONS: &[&str] = &[PROTOCOL_VERSION, "2025-03-26", "2024-11-05"];

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;
pub const RESOURCE_NOT_FOUND: i64 = -32002;

/// The longest line we accept (32 MiB); longer lines are rejected without parsing.
const MAX_LINE: usize = 32 * 1024 * 1024;

/// The `instructions` string sent on initialize.
pub const INSTRUCTIONS: &str = "FigCraft is an interface design tool: pages hold frames, \
groups, shapes, text, components and instances, with auto layout, styles, variables and prototyping. \
Coordinates are page units (1 unit = 1 px at 100% zoom), x right and y DOWN. create_node and set_properties \
take x/y RELATIVE TO THE PARENT (the page when there is no parent, so page coordinates); inspect_document \
reports both x/y relative to the parent frame (groups don't count) and absoluteBounds in page coordinates. Children of an auto-layout frame are \
positioned by the layout (set layout, gap, padding, mainAlign, crossAlign, sizingH/sizingV instead). \
Every menu item, panel action and shortcut is a command: find ids and params with list_commands (use a filter) \
and run them with run_command, or several as one undo step with batch. Commands act on `ids` when given, else \
on the selection; new layers become the selection. Colours are \"#RRGGBB\" or \"#RRGGBBAA\". \
Repeated UI (buttons, inputs, cards, list rows, tab bars, icons) is a component: build it once, make it one with \
component.create (or create_node type component), then place every other copy with \
instance.create {component, parent?, x?, y?} instead of duplicating layers, so every copy follows its main component. \
States and sizes are variants of one set: name the mains Property=value (State=Default, State=Hover) and run \
component.combineVariants on them; component.addVariant {id} adds one more. What changes from copy to copy is a \
component property: component.addProperty {id, name, type: text|boolean|instanceSwap, layer} on the component (on the \
set once its variants are combined, then component.bindProperty {layer, property} for each other variant's layer), and \
instance.setProperties {ids, properties} sets it on each copy. get_node shows whether a layer is an instance and of \
which main. Verify your work: \
inspect_document / get_node return the layer tree as JSON (check sizes, fills, layout, overrides), and \
screenshot returns a PNG of the page or of given layers to look at. undo/redo step through history. \
Comments: comment.list returns threads (text, anchor node id, frame, page, x/y, replies); fix open ones, \
reply with what changed, then resolve (a reply reopens a thread). To react to new feedback, call \
wait_for_changes {after, timeoutMs} and pass the returned cursor back. \
Design review: design.audit {scope} reports spacing, radii, type, colour, contrast, copy and naming findings \
with severities; design.fix repairs the fixable ones as one undo step; design.rules lists the rules and \
presets; design.configure {preset, grid, radii, brand, disabled} sets the file's design system, and \
design.assert {failOn, minScore} is a read-only CI gate. \
Resources: figcraft://document, figcraft://node/{id}, figcraft://command/{id}, figcraft://comments. \
A layer link the user copied (Copy link to selection, Cmd/Ctrl+L: figcraft://node/{id}) works wherever a layer id \
goes, and as that layer's resource. \
prompts/list has workflows, including fix_comments, design_review and implement_design (build the selected design in a codebase).";

/// Commands that operate on the session or app as a whole rather than a single bound document:
/// sticky session binding must not inject `document` into them, so an agent can still list open
/// files, open or create another file, or switch tabs even after its previously bound tab closed.
fn is_session_global_command(cmd: &str, params: &Value) -> bool {
    if matches!(
        cmd,
        "doc.list"
            | "doc.switch"
            | "doc.nextTab"
            | "doc.previousTab"
            | "doc.home"
            | "file.new"
            | "file.newBoard"
            | "file.open"
            | "file.openRecent"
            | "file.reopenClosed"
            | "file.refresh"
            | "file.recover"
            | "file.moveTab"
            | "text.fonts"
    ) {
        return true;
    }
    if cmd == "file.close" {
        // Explicit `index` or `id` names the tab to close directly; without either, target the bound doc.
        return params.get("index").is_some_and(|v| !v.is_null()) || params.get("id").is_some_and(|v| !v.is_null());
    }
    ["window.", "pref.", "font.", "projects."].iter().any(|prefix| cmd.starts_with(prefix))
}

/// An MCP server bound to one backend.
pub struct Server {
    backend: Box<dyn Backend>,
    initialized: bool,
    /// The automation roots every request's file access is confined to (`--automation-read-root`,
    /// `--automation-write-root`), if any.
    roots: Option<Arc<Roots>>,
    /// The client's name from `initialize` (`clientInfo.title`, else `.name`; empty until then):
    /// every command runs as this AI agent, so its comments are signed with it, not the user's name.
    agent: String,
    /// Unique identifier for this MCP server instance so concurrent sessions of the same client
    /// (e.g. two Claude Code windows) keep isolated selections, pages, presence and undo stacks.
    agent_session: String,
    /// The document uid this MCP session is sticky-bound to (set by `open_file`, `file.new`,
    /// `doc.switch`, etc.): omitted `document` arguments on document-scoped tools default here
    /// instead of drifting to whatever tab is currently in front.
    bound_document: Option<Value>,
}

/// The backend as the MCP client's AI agent: `engine.execute` carries its name (`agent`), and
/// document/canvas methods carry its unique `agentSession` for selection, page and undo isolation.
struct AsAgent<'a> {
    inner: &'a mut dyn Backend,
    agent: &'a str,
    agent_session: &'a str,
}

impl Backend for AsAgent<'_> {
    fn call(&mut self, method: &str, mut params: Value) -> Result<Value, String> {
        if let Some(p) = params.as_object_mut() {
            if method == "engine.execute" {
                p.insert("agent".into(), json!(self.agent));
            }
            if matches!(method, "engine.execute" | "document.inspect" | "node.get" | "ui.render" | "ui.key" | "ui.pointer" | "ui.type") {
                p.insert("agentSession".into(), json!(self.agent_session));
            }
        }
        self.inner.call(method, params)
    }

    fn has_ui(&self) -> bool {
        self.inner.has_ui()
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn render_png(&mut self, ids: &[u64], scale: f64) -> Result<Vec<u8>, String> {
        self.inner.render_png(ids, scale)
    }

    fn screenshot_png(&mut self) -> Result<Vec<u8>, String> {
        self.inner.screenshot_png()
    }

    fn window_png(&mut self, window: u64) -> Result<Vec<u8>, String> {
        self.inner.window_png(window)
    }

    fn agent_folders(&mut self) -> Result<Value, String> {
        self.inner.agent_folders()
    }
}

fn response(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

/// The name an `initialize` request gives its client (`clientInfo.title`, else `.name`; empty
/// without one). The engine keeps 64 characters of it; this only bounds what each call carries.
fn client_name(params: &Value) -> String {
    let name = |k: &str| params.get("clientInfo").and_then(|i| i.get(k)).and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty());
    name("title").or_else(|| name("name")).unwrap_or_default().chars().take(256).collect()
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload.downcast_ref::<&str>().map(ToString::to_string).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into())
}

impl Server {
    pub fn new(backend: Box<dyn Backend>) -> Self {
        static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
        let n = NEXT_SESSION.fetch_add(1, Ordering::Relaxed);
        let agent_session = format!("mcp-{}-{n}", std::process::id());
        Self { backend, initialized: false, roots: None, agent: String::new(), agent_session, bound_document: None }
    }

    /// Confine the files every request reads and writes to `roots` (see
    /// [`figcraft_engine::file_access`]).
    pub fn with_roots(mut self, roots: Option<Roots>) -> Self {
        self.roots = roots.map(Arc::new);
        self
    }

    /// A server over a fresh headless session.
    pub fn headless() -> Self {
        Self::new(Box::new(crate::Headless::new()))
    }

    pub fn backend(&mut self) -> &mut dyn Backend {
        self.backend.as_mut()
    }

    /// Whether the client has sent `notifications/initialized`.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Serve newline-delimited JSON-RPC until `input` closes. stdout is the protocol stream; logs
    /// go to stderr. An oversized frame gets an error and closes the stream without draining it.
    pub fn serve(&mut self, mut input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
        let mut line = Vec::new();
        loop {
            line.clear();
            if (&mut input).take((MAX_LINE + 1) as u64).read_until(b'\n', &mut line)? == 0 {
                break;
            }
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.len() > MAX_LINE {
                writeln!(output, "{}", error(Value::Null, INVALID_REQUEST, "message too large"))?;
                output.flush()?;
                break;
            }
            let text = String::from_utf8_lossy(&line);
            if let Some(reply) = self.handle_line(&text) {
                output.write_all(reply.as_bytes())?;
                output.write_all(b"\n")?;
                output.flush()?;
            }
        }
        Ok(())
    }

    /// Handle one line; returns the reply line (None for notifications and blank lines).
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        if line.len() > MAX_LINE {
            return Some(error(Value::Null, INVALID_REQUEST, "message too large").to_string());
        }
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        let reply = match serde_json::from_str::<Value>(line) {
            Ok(Value::Array(batch)) => {
                // Batches were removed in 2025-06-18; still answer older clients sensibly.
                if batch.is_empty() {
                    Some(error(Value::Null, INVALID_REQUEST, "empty batch"))
                } else {
                    let replies: Vec<Value> = batch.into_iter().take(1000).filter_map(|m| self.handle(m)).collect();
                    (!replies.is_empty()).then_some(Value::Array(replies))
                }
            }
            Ok(msg) => self.handle(msg),
            Err(e) => Some(error(Value::Null, PARSE_ERROR, format!("parse error: {e}"))),
        };
        reply.map(|r| r.to_string())
    }

    /// Handle one JSON-RPC message; `None` for notifications and responses.
    pub fn handle(&mut self, msg: Value) -> Option<Value> {
        let Value::Object(o) = &msg else { return Some(error(Value::Null, INVALID_REQUEST, "message must be a JSON object")) };
        let id = o.get("id").cloned();
        let Some(method) = o.get("method").and_then(Value::as_str) else {
            // A response to a server→client request (we send none): ignore.
            if o.contains_key("result") || o.contains_key("error") {
                return None;
            }
            return Some(error(id.filter(|i| i.is_string() || i.is_number()).unwrap_or(Value::Null), INVALID_REQUEST, "missing `method` (a string)"));
        };
        let params = o.get("params").cloned().unwrap_or(Value::Null);
        let Some(id) = id else {
            self.notification(method);
            return None;
        };
        if !(id.is_string() || id.is_number()) {
            return Some(error(Value::Null, INVALID_REQUEST, "`id` must be a string or number"));
        }
        if !(params.is_object() || params.is_null()) {
            return Some(error(id, INVALID_PARAMS, "`params` must be an object"));
        }
        // A bug that panics fails this request only; the server keeps serving.
        let roots = self.roots.clone();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| confined(roots.as_ref(), || self.request(method, &params)))).unwrap_or_else(
            |p| Err((INTERNAL_ERROR, format!("internal error in `{method}`: {} (please report this bug)", panic_message(p.as_ref())))),
        );
        Some(match r {
            Ok(r) => response(id, r),
            Err((code, m)) => error(id, code, m),
        })
    }

    /// What `initialize` says about the automation roots.
    fn roots_note(&self) -> String {
        let Some(r) = &self.roots else { return String::new() };
        let j = r.to_json();
        let files = format!(" Files: only these folders may be read: {}; written: {} (any other path is refused).", j["read"], j["write"]);
        if r.allowed_servers().is_empty() {
            files
        } else {
            format!(
                "{files} Collaboration: may only join links on {} and publish or share files there; other network requests are refused.",
                j["allowedServers"]
            )
        }
    }

    fn notification(&mut self, method: &str) {
        match method {
            "notifications/initialized" => self.initialized = true,
            "notifications/cancelled" | "notifications/progress" | "notifications/roots/list_changed" => {}
            other => log::debug!("ignoring notification {other}"),
        }
    }

    /// The backend, acting as the client's agent.
    fn as_agent(&mut self) -> AsAgent<'_> {
        AsAgent { inner: self.backend.as_mut(), agent: &self.agent, agent_session: &self.agent_session }
    }

    /// Inject the session's sticky `bound_document` into document-scoped calls that omitted
    /// `document`, so concurrent tabs or another agent opening a file cannot silently redirect calls.
    fn apply_bound_document(&self, tool: &str, args: &mut Value) {
        let Some(bound) = &self.bound_document else { return };
        if !DOCUMENT_TOOLS.contains(&tool) {
            return;
        }
        if args.is_null() {
            *args = json!({});
        }
        let Some(obj) = args.as_object_mut() else { return };
        if obj.get("document").is_some_and(|v| !v.is_null()) {
            return;
        }
        // A window screenshot captures whatever is in front; binding it to a background tab would fail.
        if tool == "screenshot" && obj.get("window").is_some_and(|v| matches!(v, Value::Bool(true) | Value::Number(_))) {
            return;
        }
        if tool == "run_command" {
            let cmd = obj.get("command").and_then(Value::as_str).unwrap_or_default();
            let params = obj.get("params").unwrap_or(&Value::Null);
            if is_session_global_command(cmd, params) {
                return;
            }
        }
        obj.insert("document".into(), bound.clone());
    }

    /// Update `bound_document` when a tool call opens, creates, switches or closes a document.
    fn update_bound_document(&mut self, tool: &str, args: &Value, result: &crate::tools::ToolResult) {
        if result.is_error {
            return;
        }
        let parsed: Option<Value> = serde_json::from_str(result.first_text()).ok();
        match tool {
            "open_file" => {
                let id = parsed
                    .as_ref()
                    .and_then(|v| v.pointer("/opened/id").or_else(|| v.pointer("/document/id")))
                    .filter(|v| !v.is_null())
                    .cloned();
                if let Some(id) = id {
                    self.bound_document = Some(id);
                }
            }
            "run_command" => {
                let cmd = args.get("command").and_then(Value::as_str).unwrap_or_default();
                match cmd {
                    "file.new" | "file.newBoard" | "file.open" | "file.reopenClosed" | "file.duplicate" | "doc.switch" | "doc.nextTab"
                    | "doc.previousTab" => {
                        if let Some(id) = parsed.as_ref().and_then(|v| v.get("id")).filter(|v| !v.is_null()).cloned() {
                            self.bound_document = Some(id);
                        }
                    }
                    "file.close" => {
                        let params = args.get("params").unwrap_or(&Value::Null);
                        let closed_explicit = params.get("id").filter(|v| !v.is_null());
                        let closed_bound = match (closed_explicit, &self.bound_document) {
                            (Some(id), Some(bound)) => id == bound,
                            (None, _) if params.get("index").is_none_or(Value::is_null) => true,
                            _ => false,
                        };
                        if closed_bound {
                            self.bound_document = None;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn request(&mut self, method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "initialize" => {
                self.agent = client_name(params);
                let asked = params.get("protocolVersion").and_then(Value::as_str).unwrap_or(PROTOCOL_VERSION);
                let version = if SUPPORTED_VERSIONS.contains(&asked) { asked } else { PROTOCOL_VERSION };
                Ok(json!({
                    "protocolVersion": version,
                    "capabilities": {
                        "tools": {"listChanged": false},
                        "resources": {"subscribe": false, "listChanged": false},
                        "prompts": {"listChanged": false},
                    },
                    "serverInfo": {"name": "figcraft", "title": "FigCraft", "version": env!("CARGO_PKG_VERSION")},
                    "instructions": format!("{INSTRUCTIONS} Backend: {}.{}", self.backend.describe(), self.roots_note()),
                }))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tool_definitions()})),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).ok_or((INVALID_PARAMS, "missing tool `name` (a string)".to_string()))?;
                let mut args = params.get("arguments").cloned().unwrap_or(Value::Null);
                if !(args.is_object() || args.is_null()) {
                    return Err((INVALID_PARAMS, "`arguments` must be an object".into()));
                }
                if !crate::tools::TOOL_NAMES.contains(&name) {
                    return Err((INVALID_PARAMS, format!("unknown tool `{name}`")));
                }
                self.apply_bound_document(name, &mut args);
                let result = call_tool(&mut self.as_agent(), name, &args);
                self.update_bound_document(name, &args, &result);
                Ok(result.to_value())
            }
            "resources/list" => Ok(resources::list(&mut self.as_agent())),
            "resources/templates/list" => Ok(resources::templates()),
            "resources/read" => {
                let uri = params.get("uri").and_then(Value::as_str).ok_or((INVALID_PARAMS, "missing `uri` (a string)".to_string()))?;
                let (mime, text) = resources::read(&mut self.as_agent(), uri).map_err(|e| match e {
                    resources::ReadError::NotFound(uri) => (RESOURCE_NOT_FOUND, format!("resource not found: {uri}")),
                    resources::ReadError::Backend(why) => (INTERNAL_ERROR, why),
                })?;
                Ok(json!({"contents": [{"uri": uri, "mimeType": mime, "text": text}]}))
            }
            "prompts/list" => Ok(prompts::list()),
            "prompts/get" => {
                let name = params.get("name").and_then(Value::as_str).ok_or((INVALID_PARAMS, "missing prompt `name` (a string)".to_string()))?;
                let args = params.get("arguments").cloned().unwrap_or(Value::Null);
                prompts::get(name, &args).map_err(|e| (INVALID_PARAMS, e))
            }
            "logging/setLevel" => Ok(json!({})),
            other => Err((METHOD_NOT_FOUND, format!("method not found: {other}"))),
        }
    }
}

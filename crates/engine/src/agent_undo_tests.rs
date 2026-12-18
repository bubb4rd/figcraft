//! Per-actor selective undo/redo on local documents: the human's Cmd/Ctrl+Z undoes only the
//! human's own edits (leaving intervening agent work intact), each MCP agent's undo only undoes
//! its own edits, redo stacks survive other actors' edits, and per-agent history caps prevent a
//! chatty agent from evicting human undo steps.

use figcraft_doc::NodeId;
use serde_json::{Value, json};

use crate::Session;

fn id(v: &Value) -> NodeId {
    NodeId(v["id"].as_u64().unwrap())
}

fn rect(s: &mut Session, agent: Option<(&str, &str)>, x: f64) -> NodeId {
    let p = json!({"x": x, "y": 0, "width": 40, "height": 40});
    let r = match agent {
        Some((name, sid)) => s.execute_as_session(Some(name), Some(sid), "shape.rectangle", &p).unwrap(),
        None => s.execute("shape.rectangle", &p).unwrap(),
    };
    id(&r)
}

#[test]
fn human_undo_skips_intervening_agent_edits_and_redo_survives_more_agent_work() {
    let mut s = Session::new();
    let h = rect(&mut s, None, 0.0);
    let a = rect(&mut s, Some(("Claude", "sess-a")), 100.0);
    assert!(s.doc().unwrap().contains(h));
    assert!(s.doc().unwrap().contains(a));

    // Human undoes: only H is removed; Agent A's layer survives intact.
    assert_eq!(s.execute("edit.undo", &json!({})).unwrap()["undone"], true);
    assert!(!s.doc().unwrap().contains(h), "human edit must be undone");
    assert!(s.doc().unwrap().contains(a), "agent edit must survive human undo");

    // Agent A makes another edit: must NOT wipe the human's redo stack!
    let b = rect(&mut s, Some(("Claude", "sess-a")), 200.0);
    assert_eq!(s.undo_depth().1, 1, "human redo stack survives agent edit");

    // Human redoes: H comes back alongside both A and B.
    assert_eq!(s.execute("edit.redo", &json!({})).unwrap()["redone"], true);
    assert!(s.doc().unwrap().contains(h), "human edit restored by selective redo");
    assert!(s.doc().unwrap().contains(a), "agent layer A kept");
    assert!(s.doc().unwrap().contains(b), "agent layer B kept");
}

#[test]
fn each_agent_undoes_only_its_own_edits_never_human_or_other_agents() {
    let mut s = Session::new();
    let h = rect(&mut s, None, 0.0);
    let a = rect(&mut s, Some(("Claude", "sess-a")), 100.0);
    let b = rect(&mut s, Some(("Claude", "sess-b")), 200.0);

    // Agent A undoes: only A disappears.
    assert_eq!(s.execute_as_session(Some("Claude"), Some("sess-a"), "edit.undo", &json!({})).unwrap()["undone"], true);
    assert!(s.doc().unwrap().contains(h));
    assert!(!s.doc().unwrap().contains(a));
    assert!(s.doc().unwrap().contains(b));

    // A second undo by Agent A does nothing (never touches human or Agent B).
    assert_eq!(s.execute_as_session(Some("Claude"), Some("sess-a"), "edit.undo", &json!({})).unwrap()["undone"], false);
    assert!(s.doc().unwrap().contains(h));
    assert!(s.doc().unwrap().contains(b));

    // Agent B undoes: only B disappears; human layer H remains (and Agent A's undone layer stays gone).
    assert_eq!(s.execute_as_session(Some("Claude"), Some("sess-b"), "edit.undo", &json!({})).unwrap()["undone"], true);
    assert!(s.doc().unwrap().contains(h));
    assert!(!s.doc().unwrap().contains(a));
    assert!(!s.doc().unwrap().contains(b));
}

#[test]
fn selective_undo_respects_properties_later_overwritten_by_an_agent() {
    let mut s = Session::new();
    let r = rect(&mut s, None, 0.0);
    // Human changes both x (0 -> 100) and opacity (1.0 -> 0.5) in one step.
    s.execute("node.set", &json!({"ids": [r], "props": {"x": 100, "opacity": 0.5}})).unwrap();
    // Agent overwrites x (100 -> 250) but leaves opacity untouched.
    s.execute_as_session(Some("Claude"), Some("sess-a"), "node.set", &json!({"ids": [r], "props": {"x": 250}})).unwrap();

    // Human undoes: opacity reverts to 1.0, while Agent's newer x = 250 is preserved.
    assert_eq!(s.execute("edit.undo", &json!({})).unwrap()["undone"], true);
    let node = s.doc().unwrap().node(r).unwrap();
    assert!((node.opacity - 1.0).abs() < 1e-6, "untainted property should revert (got {})", node.opacity);
    assert!(
        (node.transform.translation().x - 250.0).abs() < 1e-6,
        "agent-overwritten property should stay 250 (got {})",
        node.transform.translation().x
    );
}

#[test]
fn chatty_agent_hits_its_own_history_cap_without_evicting_human_undo_steps() {
    let mut s = Session::new();
    s.ds_mut().unwrap().history.limit = 10;
    s.ds_mut().unwrap().history.agent_limit = 3;

    let h1 = rect(&mut s, None, 0.0);
    let h2 = rect(&mut s, None, 50.0);
    for i in 0..8 {
        rect(&mut s, Some(("Claude", "sess-a")), 100.0 + f64::from(i) * 20.0);
    }

    assert_eq!(s.undo_depth().0, 2, "human still has both undo steps");
    assert_eq!(s.execute("edit.undo", &json!({})).unwrap()["undone"], true);
    assert!(!s.doc().unwrap().contains(h2));
    assert!(s.doc().unwrap().contains(h1));
    assert_eq!(s.execute("edit.undo", &json!({})).unwrap()["undone"], true);
    assert!(!s.doc().unwrap().contains(h1));
}

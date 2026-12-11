use figcraft_color::BlendMode;
use figcraft_doc::{EffectKind, NodeKind};

use super::{
    Affine, BTreeMap, Direction, Document, HashMap, HashSet, Node, NodeId, OverlayPosition, Paint, PaintKind, Point, Rect, Transition, Vec2,
    VecDeque, pos2,
};

// ---------------------------------------------------------------------------------------------
// Pure prototype logic (tested below).

/// Layer names from below `root` down to `id`, joined (the smart-animate matching key).
pub fn name_path(doc: &Document, root: NodeId, id: NodeId) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    let mut cur = id;
    for _ in 0..1024 {
        if cur == root {
            parts.reverse();
            return Some(parts.join("\u{1f}"));
        }
        let n = doc.node(cur)?;
        parts.push(n.name.as_str());
        cur = n.parent?;
    }
    None
}

/// Smart-animate pairs `(from layer, to layer)`: same name path below the two roots; repeated
/// paths pair up in layer order.
pub fn match_layers(from: &Document, from_root: NodeId, to: &Document, to_root: NodeId) -> Vec<(NodeId, NodeId)> {
    let mut pool: HashMap<String, VecDeque<NodeId>> = HashMap::new();
    for id in from.subtree(from_root).into_iter().skip(1) {
        if let Some(p) = name_path(from, from_root, id) {
            pool.entry(p).or_default().push_back(id);
        }
    }
    let mut out = Vec::new();
    for id in to.subtree(to_root).into_iter().skip(1) {
        if let Some(p) = name_path(to, to_root, id)
            && let Some(q) = pool.get_mut(&p)
            && let Some(f) = q.pop_front()
        {
            out.push((f, id));
        }
    }
    out
}

pub(super) fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Centre, rotation and scale of a node box `(w, h)` placed by `m`.
fn decompose(m: Affine, (w, h): (f64, f64)) -> Option<[f64; 5]> {
    let [a, b, c, d, _, _] = m.as_coeffs();
    let sx = a.hypot(b);
    if !sx.is_finite() || sx < 1e-9 {
        return None;
    }
    let sy = (a * d - b * c) / sx;
    let ctr = m * Point::new(w / 2.0, h / 2.0);
    Some([ctr.x, ctr.y, b.atan2(a), sx, sy])
}

/// Interpolate two placements of a box: centre, rotation (shortest way round) and scale; the box
/// size is `size` (already interpolated).
pub fn lerp_transform(a: Affine, sa: (f64, f64), b: Affine, sb: (f64, f64), size: (f64, f64), t: f64) -> Affine {
    match (decompose(a, sa), decompose(b, sb)) {
        (Some(x), Some(y)) if (x[4] < 0.0) == (y[4] < 0.0) => {
            let mut da = y[2] - x[2];
            while da > std::f64::consts::PI {
                da -= std::f64::consts::TAU;
            }
            while da < -std::f64::consts::PI {
                da += std::f64::consts::TAU;
            }
            let (cx, cy) = (lerp(x[0], y[0], t), lerp(x[1], y[1], t));
            let ang = x[2] + da * t;
            let (sx, sy) = (lerp(x[3], y[3], t), lerp(x[4], y[4], t));
            Affine::translate((cx, cy)) * Affine::rotate(ang) * Affine::scale_non_uniform(sx, sy) * Affine::translate((-size.0 / 2.0, -size.1 / 2.0))
        }
        _ => {
            if t < 0.5 {
                a
            } else {
                b
            }
        }
    }
}

const EPS: f64 = 1e-6;

/// Most independent animated subtrees drawn as GPU layer sprites before falling back to retained
/// dirty-rect rendering.
const MAX_SPRITES: usize = 32;

/// Highest scale-up factor allowed for a pre-rendered GPU sprite (past this, retained rendering
/// keeps the scaled shape sharp without allocating a huge texture).
const MAX_SPRITE_SCALE: f64 = 4.0;

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= EPS
}

fn affine_approx_eq(a: Affine, b: Affine) -> bool {
    a.as_coeffs().iter().zip(b.as_coeffs().iter()).all(|(x, y)| (x - y).abs() <= EPS)
}

fn paints_differ(from: &[Paint], to: &[Paint]) -> bool {
    from.iter().zip(to.iter()).any(|(f, p)| {
        matches!(
            (&f.kind, &p.kind),
            (PaintKind::Solid { color: fc }, PaintKind::Solid { color: tc }) if fc != tc || (f.opacity - p.opacity).abs() > 1e-6
        )
    })
}

fn lerp_paints(from: &[Paint], to: &mut [Paint], t: f64) {
    for (f, p) in from.iter().zip(to.iter_mut()) {
        if let (PaintKind::Solid { color: fc }, PaintKind::Solid { color: tc }) = (&f.kind, &mut p.kind) {
            *tc = fc.lerp(*tc, t.clamp(0.0, 1.0) as f32);
            p.opacity = lerp(f64::from(f.opacity), f64::from(p.opacity), t.clamp(0.0, 1.0)) as f32;
        }
    }
}

#[derive(Clone)]
struct MatchedStep {
    id: NodeId,
    parent: NodeId,
    parent_rel_d: Affine,
    rel_s: Affine,
    rel_d: Affine,
    size_s: (f64, f64),
    size_d: (f64, f64),
    opacity_s: f32,
    opacity_d: f32,
    corners_s: [f64; 4],
    corners_d: [f64; 4],
    fills_s: Option<Vec<Paint>>,
    strokes_s: Option<Vec<Paint>>,
    morphs: bool,
    moves: bool,
    fades: bool,
    to_local: Affine,
}

#[derive(Clone)]
enum EvalOp {
    Matched(Box<MatchedStep>),
    UnmatchedPass { id: NodeId, parent: NodeId, parent_rel_d: Affine, local: Affine },
}

#[derive(Clone, Copy)]
struct FadeStep {
    id: NodeId,
    orig_opacity: f32,
    fade_in: bool,
}

/// How one GPU layer sprite moves and fades across eased progress `t`.
#[derive(Clone, Copy)]
pub(super) enum SpriteMotion {
    Matched { rel_s: Affine, rel_d: Affine, rel_d_inv: Affine, size: (f64, f64), opacity_s: f32, opacity_d: f32 },
    Fade { orig_opacity: f32, fade_in: bool },
}

/// One animated subtree that can be rasterised once at native scale and composited on the GPU.
#[derive(Clone, Copy)]
pub(super) struct SpriteSpec {
    pub(super) id: NodeId,
    pub(super) motion: SpriteMotion,
    /// Axis-aligned page-space clip from clipping ancestors (when any).
    pub(super) clip_page: Option<figcraft_geom::Rect>,
    /// Scale multiplier over the base frame's pixel scale (≥ 1.0) so scaling down from a larger
    /// source never stretches a smaller texture.
    pub(super) scale_boost: f64,
}

impl SpriteSpec {
    /// Page-space delta transform (from `base`'s placement to progress `t`) and opacity at `t`.
    pub(super) fn eval(&self, tw: Affine, tw_inv: Affine, t: f64) -> (Affine, f32) {
        let t = if t.is_finite() { t.max(-1.0) } else { 1.0 };
        let fade = t.clamp(0.0, 1.0);
        match self.motion {
            SpriteMotion::Matched { rel_s, rel_d, rel_d_inv, size, opacity_s, opacity_d } => {
                let xf = lerp_transform(rel_s, size, rel_d, size, size, t);
                let delta = tw * xf * rel_d_inv * tw_inv;
                let alpha = lerp(f64::from(opacity_s), f64::from(opacity_d), fade).clamp(0.0, 1.0) as f32;
                (delta, alpha)
            }
            SpriteMotion::Fade { orig_opacity, fade_in } => {
                let factor = if fade_in { fade } else { 1.0 - fade };
                (Affine::IDENTITY, (f64::from(orig_opacity) * factor).clamp(0.0, 1.0) as f32)
            }
        }
    }
}

/// Precomputed smart-animate plan between two states: built once when the transition starts so
/// each frame only touches the layers that actually change (preserving structural sharing for
/// [`figcraft_render::Retained`]) and identifies when GPU layer sprites can skip CPU redraws.
pub(super) struct SmartPlan {
    to: Document,
    pub(super) base: Document,
    pub(super) to_root: NodeId,
    root_fills: Option<Vec<Paint>>,
    ops: Vec<EvalOp>,
    fades: Vec<FadeStep>,
    pub(super) tw: Affine,
    pub(super) tw_inv: Affine,
    pub(super) sprites: Option<Vec<SpriteSpec>>,
}

impl SmartPlan {
    pub(super) fn new(from: &Document, from_root: NodeId, to: &Document, to_root: NodeId) -> Self {
        let mut base = to.clone();
        let pairs = match_layers(from, from_root, to, to_root);
        let src_of: HashMap<NodeId, NodeId> = pairs.iter().map(|(f, d)| (*d, *f)).collect();
        let dst_of: HashMap<NodeId, NodeId> = pairs.iter().copied().collect();
        let fw_inv = from.world_transform(from_root).inverse();
        let tw = to.world_transform(to_root);
        let tw_inv = tw.inverse();

        let root_fills =
            from.node(from_root).zip(to.node(to_root)).filter(|(fr, tr)| paints_differ(&fr.fills, &tr.fills)).map(|(fr, _)| fr.fills.clone());

        let mut ops = Vec::new();
        let mut fades = Vec::new();
        let mut faded: HashSet<NodeId> = HashSet::new();
        let mut moving_ancestors: HashSet<NodeId> = HashSet::new();

        for id in to.subtree(to_root).into_iter().skip(1) {
            let Some(n) = to.node(id) else { continue };
            let parent = n.parent.unwrap_or(to_root);
            let parent_moves = moving_ancestors.contains(&parent);
            match src_of.get(&id).and_then(|s| from.node(*s).map(|sn| (*s, sn))) {
                Some((s, sn)) => {
                    let rel_s = fw_inv * from.world_transform(s);
                    let rel_d = tw_inv * to.world_transform(id);
                    let moves = !affine_approx_eq(rel_s, rel_d);
                    let same_size = approx(sn.width, n.width) && approx(sn.height, n.height);
                    let same_corners = sn.corners.radii.iter().zip(n.corners.radii.iter()).all(|(a, b)| approx(*a, *b));
                    let fills_s = paints_differ(&sn.fills, &n.fills).then(|| sn.fills.clone());
                    let strokes_s = paints_differ(&sn.strokes, &n.strokes).then(|| sn.strokes.clone());
                    let morphs = !same_size || !same_corners || fills_s.is_some() || strokes_s.is_some();
                    let fades_op = (sn.opacity - n.opacity).abs() > 1e-6;
                    if moves || morphs {
                        moving_ancestors.insert(id);
                    }
                    if moves || morphs || fades_op || parent_moves {
                        let parent_rel_d = tw_inv * to.world_transform(parent);
                        ops.push(EvalOp::Matched(Box::new(MatchedStep {
                            id,
                            parent,
                            parent_rel_d,
                            rel_s,
                            rel_d,
                            size_s: (sn.width, sn.height),
                            size_d: (n.width, n.height),
                            opacity_s: sn.opacity,
                            opacity_d: n.opacity,
                            corners_s: sn.corners.radii,
                            corners_d: n.corners.radii,
                            fills_s,
                            strokes_s,
                            morphs,
                            moves,
                            fades: fades_op,
                            to_local: n.transform,
                        })));
                    }
                }
                None => {
                    if !faded.contains(&parent) {
                        fades.push(FadeStep { id, orig_opacity: n.opacity, fade_in: true });
                    }
                    faded.insert(id);
                    if parent_moves {
                        moving_ancestors.insert(id);
                        let parent_rel_d = tw_inv * to.world_transform(parent);
                        ops.push(EvalOp::UnmatchedPass { id, parent, parent_rel_d, local: n.transform });
                    }
                }
            }
        }

        // Source-only top subtrees are pasted into `base` once so their ids stay stable across frames.
        let tops: Vec<NodeId> = from
            .subtree(from_root)
            .into_iter()
            .skip(1)
            .filter(|id| !dst_of.contains_key(id))
            .filter(|id| from.node(*id).and_then(|n| n.parent).is_some_and(|p| p == from_root || dst_of.contains_key(&p)))
            .collect();
        for id in tops {
            let Some(n) = from.node(id) else { continue };
            let pf = n.parent.unwrap_or(from_root);
            let matched_parent = dst_of.get(&pf).copied().filter(|p| base.node(*p).is_some_and(|pn| pn.kind.is_container()));
            let (parent, local) = match matched_parent {
                Some(p) if pf != from_root => (p, n.transform),
                _ => (to_root, fw_inv * from.world_transform(id)),
            };
            let nodes: Vec<Node> = from.subtree(id).into_iter().filter_map(|i| from.node(i).cloned()).collect();
            let mut map = BTreeMap::new();
            for nn in &nodes {
                map.insert(nn.id, base.alloc_id());
            }
            let index = from.index_in_parent(id);
            if let Ok(new) = base.paste_nodes(&nodes, &map, id, parent, index)
                && let Some(m) = base.node_mut(new)
            {
                m.transform = local;
                fades.push(FadeStep { id: new, orig_opacity: m.opacity, fade_in: false });
            }
        }

        let mut plan = Self { to: to.clone(), base, to_root, root_fills, ops, fades, tw, tw_inv, sprites: None };
        plan.sprites = plan.plan_sprites();
        plan
    }

    /// Evaluate the transition at eased progress `t`, mutating only nodes that differ from `base`.
    pub(super) fn eval(&self, t: f64) -> Document {
        // Springs and back easings go past 1 before they settle: matched layers overshoot too.
        if !t.is_finite() || t == 1.0 {
            return self.to.clone();
        }
        let t = t.max(-1.0);
        let fade = t.clamp(0.0, 1.0);
        let mut out = self.base.clone();
        if let Some(fr_fills) = &self.root_fills
            && let Some(m) = out.node_mut(self.to_root)
        {
            lerp_paints(fr_fills, &mut m.fills, t);
        }
        let mut interp: HashMap<NodeId, Affine> = HashMap::new();
        interp.insert(self.to_root, Affine::IDENTITY);
        for op in &self.ops {
            match op {
                EvalOp::Matched(s) => {
                    let p_interp = interp.get(&s.parent).copied().unwrap_or(s.parent_rel_d);
                    let (w, h) =
                        if s.morphs { (lerp(s.size_s.0, s.size_d.0, t).max(0.0), lerp(s.size_s.1, s.size_d.1, t).max(0.0)) } else { s.size_d };
                    let xf = if s.moves || s.morphs { lerp_transform(s.rel_s, s.size_s, s.rel_d, s.size_d, (w, h), t) } else { s.rel_d };
                    interp.insert(s.id, xf);
                    let local = p_interp.inverse() * xf;
                    let local_changed = !affine_approx_eq(local, s.to_local);
                    let op_val = if s.fades { lerp(f64::from(s.opacity_s), f64::from(s.opacity_d), fade) as f32 } else { s.opacity_d };
                    let op_changed = (op_val - s.opacity_d).abs() > 1e-6;
                    if !local_changed && !op_changed && !s.morphs {
                        continue;
                    }
                    if let Some(m) = out.node_mut(s.id) {
                        if s.morphs {
                            m.width = w;
                            m.height = h;
                            for (r, (a, b)) in m.corners.radii.iter_mut().zip(s.corners_s.iter().zip(s.corners_d.iter())) {
                                *r = lerp(*a, *b, t).max(0.0);
                            }
                            if let Some(fs) = &s.fills_s {
                                lerp_paints(fs, &mut m.fills, t);
                            }
                            if let Some(ss) = &s.strokes_s {
                                lerp_paints(ss, &mut m.strokes, t);
                            }
                        }
                        if local_changed {
                            m.transform = local;
                        }
                        if op_changed {
                            m.opacity = op_val;
                        }
                    }
                }
                EvalOp::UnmatchedPass { id, parent, parent_rel_d, local } => {
                    let p_interp = interp.get(parent).copied().unwrap_or(*parent_rel_d);
                    interp.insert(*id, p_interp * *local);
                }
            }
        }
        for f in &self.fades {
            let factor = if f.fade_in { fade } else { 1.0 - fade };
            let op_val = f.orig_opacity * factor as f32;
            if let Some(m) = out.node_mut(f.id) {
                m.opacity = op_val;
            }
        }
        out
    }

    /// Whether the transition can be drawn as one static base texture plus rigid GPU sprites
    /// without visual differences from [`Self::eval`]. Returns sprites in paint order.
    fn plan_sprites(&self) -> Option<Vec<SpriteSpec>> {
        if self.root_fills.is_some() {
            return None;
        }
        let mut matched_by_id: HashMap<NodeId, &MatchedStep> = HashMap::new();
        for op in &self.ops {
            if let EvalOp::Matched(s) = op {
                if s.morphs {
                    return None;
                }
                matched_by_id.insert(s.id, s.as_ref());
            }
        }
        let fade_by_id: HashMap<NodeId, FadeStep> = self.fades.iter().map(|f| (f.id, *f)).collect();

        // Collect topmost animated subtrees in paint order (top-down DFS over `base`).
        let mut sprite_roots: Vec<NodeId> = Vec::new();
        let mut sprite_descendants: HashSet<NodeId> = HashSet::new();
        for id in self.base.subtree(self.to_root).into_iter().skip(1) {
            if sprite_descendants.contains(&id) {
                continue;
            }
            let is_matched_root = matched_by_id.get(&id).is_some_and(|s| s.moves || s.fades);
            if !is_matched_root && !fade_by_id.contains_key(&id) {
                continue;
            }
            let Some(n) = self.base.node(id) else { continue };
            sprite_descendants.extend(self.base.subtree(id));
            if !n.visible {
                continue;
            }
            sprite_roots.push(id);
            if sprite_roots.len() > MAX_SPRITES {
                return None;
            }
        }
        if sprite_roots.is_empty() {
            return None;
        }

        let mut specs = Vec::with_capacity(sprite_roots.len());
        let mut swept_boxes = Vec::with_capacity(sprite_roots.len());
        for &id in &sprite_roots {
            let (spec, swept) = self.build_sprite_spec(id, &matched_by_id, &fade_by_id)?;
            specs.push(spec);
            swept_boxes.push(swept);
        }

        if self.has_overlapping_upper_static(&sprite_roots, &sprite_descendants, &swept_boxes)? {
            return None;
        }
        Some(specs)
    }

    fn build_sprite_spec(
        &self,
        id: NodeId,
        matched_by_id: &HashMap<NodeId, &MatchedStep>,
        fade_by_id: &HashMap<NodeId, FadeStep>,
    ) -> Option<(SpriteSpec, figcraft_geom::Rect)> {
        let n = self.base.node(id)?;
        if n.is_mask {
            return None;
        }
        let sub = self.base.subtree(id);
        let has_shadow = self.check_sprite_subtree(&sub, id, matched_by_id, fade_by_id)?;
        let (motion, scale_boost) = self.sprite_motion(id, &sub, has_shadow, matched_by_id, fade_by_id)?;
        let sprite_bounds = figcraft_render::export_bounds(&self.base, id)?;
        let probe = SpriteSpec { id, motion, clip_page: None, scale_boost };
        let swept = swept_bounds(sprite_bounds, &probe, self.tw, self.tw_inv);
        let clip_page = self.ancestor_clip(id, swept)?;
        let clipped_swept = clip_page.map_or(swept, |c| swept.intersect(c));
        Some((SpriteSpec { id, motion, clip_page, scale_boost }, clipped_swept))
    }

    /// Check subtree effects, blend modes and nested fades; returns whether any visible node casts
    /// a shadow.
    fn check_sprite_subtree(
        &self,
        sub: &[NodeId],
        root: NodeId,
        matched_by_id: &HashMap<NodeId, &MatchedStep>,
        fade_by_id: &HashMap<NodeId, FadeStep>,
    ) -> Option<bool> {
        let mut has_shadow = false;
        for &sub_id in sub {
            let Some(sn) = self.base.node(sub_id) else { continue };
            if !sn.visible {
                continue;
            }
            if !matches!(sn.blend, BlendMode::PassThrough | BlendMode::Normal) {
                return None;
            }
            for e in &sn.effects {
                if !e.visible {
                    continue;
                }
                match e.kind {
                    EffectKind::BackgroundBlur(_) | EffectKind::Glass(_) | EffectKind::Shader(_) => return None,
                    EffectKind::DropShadow(_) | EffectKind::InnerShadow(_) => has_shadow = true,
                    EffectKind::LayerBlur(_) | EffectKind::Noise(_) | EffectKind::Texture(_) => {}
                }
            }
            if sub_id != root && (fade_by_id.contains_key(&sub_id) || matched_by_id.get(&sub_id).is_some_and(|ms| ms.fades)) {
                return None;
            }
        }
        Some(has_shadow)
    }

    fn sprite_motion(
        &self,
        id: NodeId,
        sub: &[NodeId],
        has_shadow: bool,
        matched_by_id: &HashMap<NodeId, &MatchedStep>,
        fade_by_id: &HashMap<NodeId, FadeStep>,
    ) -> Option<(SpriteMotion, f64)> {
        if let Some(ms) = matched_by_id.get(&id) {
            let (d_s, d_d) = (decompose(ms.rel_s, ms.size_s)?, decompose(ms.rel_d, ms.size_d)?);
            if (d_s[4] < 0.0) != (d_d[4] < 0.0) || ms.rel_d.determinant().abs() <= 1e-9 {
                return None;
            }
            let mut da = d_d[2] - d_s[2];
            while da > std::f64::consts::PI {
                da -= std::f64::consts::TAU;
            }
            while da < -std::f64::consts::PI {
                da += std::f64::consts::TAU;
            }
            if da.abs() > 1e-4 && has_shadow {
                return None;
            }
            if sub.len() > 1 && !self.subtree_moves_rigidly(sub, id, matched_by_id) {
                return None;
            }
            let boost = (d_s[3].abs() / d_d[3].abs().max(1e-9)).max(d_s[4].abs() / d_d[4].abs().max(1e-9)).max(1.0);
            if !boost.is_finite() || boost > MAX_SPRITE_SCALE {
                return None;
            }
            Some((
                SpriteMotion::Matched {
                    rel_s: ms.rel_s,
                    rel_d: ms.rel_d,
                    rel_d_inv: ms.rel_d.inverse(),
                    size: ms.size_d,
                    opacity_s: ms.opacity_s,
                    opacity_d: ms.opacity_d,
                },
                boost,
            ))
        } else {
            let fs = fade_by_id.get(&id)?;
            Some((SpriteMotion::Fade { orig_opacity: fs.orig_opacity, fade_in: fs.fade_in }, 1.0))
        }
    }

    /// True if any static visible layer painted after a sprite overlaps its travel path.
    fn has_overlapping_upper_static(
        &self,
        sprite_roots: &[NodeId],
        sprite_descendants: &HashSet<NodeId>,
        swept_boxes: &[figcraft_geom::Rect],
    ) -> Option<bool> {
        let mut ancestors_of_sprites: HashSet<NodeId> = HashSet::new();
        for &sid in sprite_roots {
            for a in self.base.ancestors(sid) {
                ancestors_of_sprites.insert(a);
                if a == self.to_root {
                    break;
                }
            }
        }
        let mut seen_sprites: Vec<usize> = Vec::new();
        for id in self.base.subtree(self.to_root).into_iter().skip(1) {
            if let Some(idx) = sprite_roots.iter().position(|&s| s == id) {
                seen_sprites.push(idx);
                continue;
            }
            if seen_sprites.is_empty() || sprite_descendants.contains(&id) || ancestors_of_sprites.contains(&id) {
                continue;
            }
            let Some(n) = self.base.node(id) else { continue };
            if !n.visible {
                continue;
            }
            let b = figcraft_render::export_bounds(&self.base, id)?;
            if seen_sprites.iter().any(|&idx| rects_overlap(b, swept_boxes[idx])) {
                return Some(true);
            }
        }
        Some(false)
    }

    fn subtree_moves_rigidly(&self, sub: &[NodeId], root: NodeId, matched_by_id: &HashMap<NodeId, &MatchedStep>) -> bool {
        let Some(root_step) = matched_by_id.get(&root) else { return true };
        for &t in &[0.0, 0.5] {
            let mut interp: HashMap<NodeId, Affine> = HashMap::new();
            let root_xf = lerp_transform(root_step.rel_s, root_step.size_s, root_step.rel_d, root_step.size_d, root_step.size_d, t);
            interp.insert(root, root_xf);
            for &cid in sub.iter().skip(1) {
                let Some(n) = self.base.node(cid) else { continue };
                let parent = n.parent.unwrap_or(root);
                let Some(&p_xf) = interp.get(&parent) else { return false };
                if let Some(cs) = matched_by_id.get(&cid) {
                    let xf = lerp_transform(cs.rel_s, cs.size_s, cs.rel_d, cs.size_d, cs.size_d, t);
                    let local = p_xf.inverse() * xf;
                    if !affine_approx_eq(local, cs.to_local) {
                        return false;
                    }
                    interp.insert(cid, xf);
                } else {
                    interp.insert(cid, p_xf * n.transform);
                }
            }
        }
        true
    }

    /// Check all ancestors of `id` up to `to_root` for visual isolation and compute the combined
    /// axis-aligned page-space clip rect. Returns `None` if an ancestor disqualifies GPU sprites.
    fn ancestor_clip(&self, id: NodeId, swept: figcraft_geom::Rect) -> Option<Option<figcraft_geom::Rect>> {
        let mut clip: Option<figcraft_geom::Rect> = None;
        let mut cur = id;
        for _ in 0..1024 {
            let Some(parent) = self.base.node(cur).and_then(|n| n.parent) else { break };
            let p = self.base.node(parent)?;
            // A mask sibling affects layers above it.
            if p.children.iter().any(|c| *c != cur && self.base.node(*c).is_some_and(|cn| cn.visible && cn.is_mask)) {
                return None;
            }
            if matches!(p.kind, NodeKind::BooleanOp { .. }) || p.is_mask {
                return None;
            }
            if !matches!(p.blend, BlendMode::PassThrough | BlendMode::Normal) || (p.opacity - 1.0).abs() > 1e-6 {
                return None;
            }
            let is_root = parent == self.to_root;
            for e in &p.effects {
                if !e.visible {
                    continue;
                }
                // On a clipped root frame, an outer drop shadow is cast from the frame's own box.
                if !(is_root && p.clip && matches!(e.kind, EffectKind::DropShadow(_))) {
                    return None;
                }
            }
            // Frame strokes draw over children: only allow if the sprite stays clear of the border.
            if p.strokes.iter().any(|s| s.visible) {
                let wb = self.base.world_bounds(parent)?;
                let w = p.stroke.weight.max(1.0);
                let inner = figcraft_geom::Rect::new(wb.x0 + w, wb.y0 + w, wb.x1 - w, wb.y1 - w);
                if !(swept.x0 >= inner.x0 && swept.y0 >= inner.y0 && swept.x1 <= inner.x1 && swept.y1 <= inner.y1) {
                    return None;
                }
            }
            if p.clip {
                let xf = self.base.world_transform(parent);
                let [a, b, c, d, _, _] = xf.as_coeffs();
                if b.abs() > EPS || c.abs() > EPS || a <= 0.0 || d <= 0.0 {
                    return None;
                }
                let wb = self.base.world_bounds(parent)?;
                let max_r = p.corners.radii.iter().copied().fold(0.0_f64, f64::max) * a.max(d);
                if max_r > EPS {
                    // Rounded clip is exact with an axis-aligned GPU clip only when the sprite
                    // never enters the rounded corner zones.
                    let in_corner_x = swept.x0 < wb.x0 + max_r || swept.x1 > wb.x1 - max_r;
                    let in_corner_y = swept.y0 < wb.y0 + max_r || swept.y1 > wb.y1 - max_r;
                    if in_corner_x && in_corner_y {
                        return None;
                    }
                }
                clip = Some(clip.map_or(wb, |prev| prev.intersect(wb)));
            }
            if is_root {
                break;
            }
            cur = parent;
        }
        Some(clip)
    }
}

fn swept_bounds(bounds: figcraft_geom::Rect, spec: &SpriteSpec, tw: Affine, tw_inv: Affine) -> figcraft_geom::Rect {
    let mut out = bounds;
    // Sample start, mid, end and mild undershoot/overshoot so overlap checks cover spring & back paths.
    for &t in &[-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25] {
        let (delta, _) = spec.eval(tw, tw_inv, t);
        out = out.union(figcraft_geom::transform_rect_bbox(delta, bounds));
    }
    out
}

fn rects_overlap(a: figcraft_geom::Rect, b: figcraft_geom::Rect) -> bool {
    a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1
}

/// The document as it looks at eased progress `t` of a smart-animate transition from
/// `from_root` (in `from`) to `to_root` (in `to`): matched layers tween position, size, rotation,
/// opacity, corner radius and solid fill colours; layers only in the destination fade in and
/// layers only in the source are copied in and fade out. Render `to_root` of the result.
pub fn smart_interpolate(from: &Document, from_root: NodeId, to: &Document, to_root: NodeId, t: f64) -> Document {
    SmartPlan::new(from, from_root, to, to_root).eval(t)
}

/// Where the outgoing and incoming frames are drawn at eased progress `t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramePlacement {
    /// Offsets as fractions of each frame's size.
    pub from_off: (f32, f32),
    pub from_alpha: f32,
    pub to_off: (f32, f32),
    pub to_alpha: f32,
    pub from_on_top: bool,
}

/// The unit vector a direction moves along (screen space, y down).
pub fn direction_vec(d: Direction) -> (f32, f32) {
    match d {
        Direction::Left => (-1.0, 0.0),
        Direction::Right => (1.0, 0.0),
        Direction::Top => (0.0, -1.0),
        Direction::Bottom => (0.0, 1.0),
    }
}

/// Frame offsets/opacities for a transition. Directions name where things move: "Move in, left"
/// brings the new frame in from the right edge moving left.
pub fn transition_frames(tr: Transition, t: f32) -> FramePlacement {
    let mul = |(x, y): (f32, f32), k: f32| (x * k, y * k);
    let base = FramePlacement { from_off: (0.0, 0.0), from_alpha: 1.0, to_off: (0.0, 0.0), to_alpha: 1.0, from_on_top: false };
    match tr {
        Transition::Instant => FramePlacement { from_alpha: 0.0, ..base },
        Transition::Dissolve | Transition::SmartAnimate => FramePlacement { to_alpha: t.clamp(0.0, 1.0), ..base },
        Transition::MoveIn { direction } => FramePlacement { to_off: mul(direction_vec(direction), -(1.0 - t)), ..base },
        Transition::MoveOut { direction } => FramePlacement { from_off: mul(direction_vec(direction), t), from_on_top: true, ..base },
        Transition::Push { direction } => {
            let d = direction_vec(direction);
            FramePlacement { from_off: mul(d, t), to_off: mul(d, -(1.0 - t)), ..base }
        }
        Transition::SlideIn { direction } => {
            let d = direction_vec(direction);
            FramePlacement { from_off: mul(d, 0.3 * t), to_off: mul(d, -(1.0 - t)), ..base }
        }
        Transition::SlideOut { direction } => {
            let d = direction_vec(direction);
            FramePlacement { from_off: mul(d, t), to_off: mul(d, -0.3 * (1.0 - t)), from_on_top: true, ..base }
        }
    }
}

/// Screen rect of an overlay of `size` over the frame drawn at `base`. A manual one sits `offset`
/// (screen points) from the top-left of `anchor`, the layer that opened it; without an offset,
/// right below it.
pub fn overlay_rect(pos: OverlayPosition, base: Rect, size: Vec2, anchor: Option<Rect>, offset: Option<Vec2>) -> Rect {
    let cx = base.center().x - size.x / 2.0;
    let cy = base.center().y - size.y / 2.0;
    let (x, y) = match pos {
        OverlayPosition::Center => (cx, cy),
        OverlayPosition::TopLeft => (base.min.x, base.min.y),
        OverlayPosition::TopCenter => (cx, base.min.y),
        OverlayPosition::TopRight => (base.max.x - size.x, base.min.y),
        OverlayPosition::BottomLeft => (base.min.x, base.max.y - size.y),
        OverlayPosition::BottomCenter => (cx, base.max.y - size.y),
        OverlayPosition::BottomRight => (base.max.x - size.x, base.max.y - size.y),
        OverlayPosition::Manual => match (anchor, offset) {
            (Some(a), Some(o)) => (a.min.x + o.x, a.min.y + o.y),
            (Some(a), None) => (a.min.x, a.max.y),
            (None, _) => (cx, cy),
        },
    };
    Rect::from_min_size(pos2(x, y), size)
}

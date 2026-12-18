use std::sync::Arc;

use super::actions::texture_scale;
use super::layout::{Layout, Place, hotspots};
use super::transition::{SmartPlan, SpriteSpec, transition_frames};
use super::{
    Anim, Color32, CornerRadius, FLASH_SECS, NodeId, OverlayState, Point, Pos2, Presenter, Rect, Stroke, StrokeKind, Transition, Vec2, pos2, vec2,
};

pub(super) fn draw(p: &mut Presenter, painter: &egui::Painter, ctx: &egui::Context, l: &Layout, now: f64) {
    let ppp = f64::from(ctx.pixels_per_point());
    let px = l.scale * ppp;
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    p.pointers = ctx
        .input(|i| i.pointer.hover_pos())
        .map(|q| std::iter::once((p.current, l.place.page(q))).chain(l.overlays.iter().map(|(id, place, _)| (*id, place.page(q)))).collect())
        .unwrap_or_default();
    // While Smart Animate plays every frame is rendered from both screens, so the screen it lands
    // on is only rendered once it is shown: rendered up front, it would hold up the transition's
    // first frames.
    let smart = p.anim.as_ref().is_some_and(|a| matches!(a.transition, Transition::SmartAnimate) && (now - a.start) / a.dur.max(1e-3) < 1.0);
    let to_tex = if smart { None } else { p.texture(ctx, &l.disp, p.current, px, now) };
    // Transition progress.
    let mut drawn = false;
    if let Some(a) = &p.anim {
        let raw = ((now - a.start) / a.dur.max(1e-3)).clamp(0.0, 1.0);
        if raw >= 1.0 {
            p.anim = None;
        } else {
            ctx.request_repaint();
            let e = a.easing.eval(raw);
            let from_place = a.from_doc.world_bounds(a.from_frame).map(|fb| Place::centered(fb, l.screen.center(), l.scale));
            if matches!(a.transition, Transition::SmartAnimate) {
                drawn = smart_frame(p, painter, ctx, l, e, now);
            } else if let (Some(ft), Some(to), Some(fp)) = (&a.from_tex, &to_tex, from_place) {
                let f = transition_frames(a.transition, e as f32);
                let from_rect = fp.rect(ft.bounds);
                let from_frame_rect = a.from_doc.world_bounds(a.from_frame).map(|b| fp.rect(b)).unwrap_or(from_rect);
                let to_rect = l.place.rect(to.bounds);
                let off = |r: Rect, o: (f32, f32)| vec2(r.width() * o.0, r.height() * o.1);
                // Without a device a dissolve shows both frames whole; on one, the screen clips.
                let dissolve_both = l.device.is_none() && matches!(a.transition, Transition::Dissolve);
                let clip = painter.with_clip_rect(if dissolve_both { l.screen.union(from_frame_rect) } else { l.screen });
                let from_rect = from_rect.translate(off(from_frame_rect, f.from_off));
                let to_rect = to_rect.translate(off(l.screen, f.to_off));
                let tint = Color32::WHITE.gamma_multiply(f.to_alpha);
                let visible = clip.clip_rect().intersect(to_rect);
                if tint.a() > 0 && visible.is_positive() && !(f.from_on_top && from_rect.contains_rect(visible)) {
                    p.visible_frame = Some(p.current);
                }
                let draw_from = |p: &egui::Painter| {
                    if f.from_alpha > 0.0 {
                        p.image(ft.tex.id(), from_rect, uv, Color32::WHITE.gamma_multiply(f.from_alpha));
                    }
                };
                let draw_to = |p: &egui::Painter| {
                    p.image(to.tex.id(), to_rect, uv, tint);
                };
                if f.from_on_top {
                    draw_to(&clip);
                    draw_from(&clip);
                } else {
                    draw_from(&clip);
                    draw_to(&clip);
                }
                drawn = true;
            }
        }
    }
    // A Smart Animate that couldn't render its frame shows the screen it lands on.
    let to_tex = if !drawn && smart { p.texture(ctx, &l.disp, p.current, px, now) } else { to_tex };
    if !drawn && let Some(to) = &to_tex {
        let on_clip = painter.with_clip_rect(l.clip);
        // A frame too big for one texture at device scale is drawn from a smaller one: the part in
        // view is drawn from a texture at device scale instead. The detail REPLACES that part of the
        // whole-frame texture (the base is drawn only around it): both start from a transparent
        // pixmap, so drawn over it a translucent layer would count twice.
        let shown = l.clip.intersect(l.place.rect(to.bounds));
        let mut detail = None;
        if shown.is_positive() {
            let (a, b) = (l.place.page(shown.min), l.place.page(shown.max));
            let visible = figcraft_geom::Rect::new(a.x, a.y, b.x, b.y);
            // A zoom, a resize or any other change of the view moves it too: the detail is rendered
            // once it is still (a frame is asked for then, as nothing else may draw one).
            let changed = p.last_view.replace((visible, px)).is_some_and(|(v, s)| !same_view(v, visible) || s != px);
            if changed {
                ctx.request_repaint();
            }
            let moving = changed || p.fling.is_some() || p.drag_scroll.is_some() || p.wheel.is_some();
            detail = p.detail_texture(ctx, &l.disp, p.current, px, to.bounds, visible, moving, now);
        }
        // One shift for both, so the detail (on the frame texture's pixel grid) stays in line.
        let base = l.place.rect(to.bounds);
        let shift = to_pixel(base.min, ppp);
        let detail = detail.map(|d| (sized(l.place.rect(d.bounds).translate(shift), &d.tex, ppp), d));
        let hole = detail.as_ref().map(|(r, _)| l.clip.intersect(*r));
        let whole = sized(base.translate(shift), &to.tex, ppp);
        if on_clip.clip_rect().intersect(whole).is_positive() {
            p.visible_frame = Some(p.current);
        }
        for part in base_parts(l.clip, hole) {
            painter.with_clip_rect(part).image(to.tex.id(), whole, uv, Color32::WHITE);
        }
        if let Some((r, d)) = detail {
            on_clip.image(d.tex.id(), r, uv, Color32::WHITE);
        }
    }
    // Overlays (each with its background and opening transition); closing ones run it backwards.
    let mut ovs: Vec<(f64, OverlayState)> =
        p.overlays.iter().map(|o| (if o.dur > 0.0 { ((now - o.opened) / o.dur).clamp(0.0, 1.0) } else { 1.0 }, o.clone())).collect();
    let mut placed: Vec<(NodeId, Place, Rect)> = l.overlays.clone();
    for ((at, o), pl) in p.closing.iter().zip(l.closing.iter()) {
        if now - at >= o.dur {
            continue;
        }
        ovs.insert(0, (1.0 - ((now - at) / o.dur.max(1e-3)).clamp(0.0, 1.0), o.clone()));
        placed.insert(0, *pl);
    }
    let on_screen = painter.with_clip_rect(l.screen);
    for ((raw, o), (id, place, orect)) in ovs.iter().zip(placed.iter()) {
        let raw = *raw;
        if raw < 1.0 {
            ctx.request_repaint();
        }
        let e = o.easing.eval(raw) as f32;
        let f = if matches!(o.transition, Transition::Instant) {
            transition_frames(Transition::Dissolve, 1.0)
        } else {
            transition_frames(o.transition, e)
        };
        if let Some(bgc) = o.background {
            let c = crate::theme::doc_c32(ctx, bgc);
            on_screen.rect_filled(l.screen, CornerRadius::ZERO, c.gamma_multiply(raw as f32));
        }
        if let Some(tex) = p.texture(ctx, &l.disp, *id, px, now) {
            let r = place.rect(tex.bounds);
            let r = sized(r.translate(to_pixel(r.min, ppp)), &tex.tex, ppp).translate(vec2(orect.width() * f.to_off.0, orect.height() * f.to_off.1));
            on_screen.image(tex.tex.id(), r, uv, Color32::WHITE.gamma_multiply(f.to_alpha));
        }
    }
    // Finished closing animations go (after drawing, so they stayed paired with the layout).
    p.closing.retain(|(at, o)| now - at < o.dur);
    // Hotspot flash after a click on nothing.
    if now < p.flash_until {
        let (root, place, clip) = l.active(p.current);
        let a = ((p.flash_until - now) / FLASH_SECS) as f32;
        let t = crate::theme::Tokens::get(ctx);
        // Against the presentation's backdrop (the design under it can be any colour).
        let mark = crate::theme::accent_over(&t, t.canvas);
        for (_, r) in hotspots(&l.disp, root, &place, clip) {
            painter.rect_filled(r, CornerRadius::same(4), mark.gamma_multiply(0.25 * a));
            // A contrasting halo outside the line keeps it visible over any colour the design has.
            painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(3.5, crate::theme::ink_on(mark).gamma_multiply(a)), StrokeKind::Outside);
            painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(1.5, mark.gamma_multiply(a)), StrokeKind::Outside);
        }
        ctx.request_repaint();
    }
}

/// Cached state for a Smart Animate transition in progress (built once per transition and dropped
/// when the transition finishes).
pub(super) struct SmartCache {
    rev: u64,
    to_frame: NodeId,
    plan: SmartPlan,
    /// Step 2 (Tier 1): pre-rendered static base + rigid GPU layer sprites.
    sprites: Option<SpriteCache>,
    /// Step 1 (Tier 2): retained dirty-rect renderer and its uploaded texture.
    retained: figcraft_render::Retained,
    retained_tex: Option<egui::TextureHandle>,
    /// Once a full retained frame exceeds the frame budget, stay on the adaptive-resolution
    /// fallback until the transition ends so it does not flicker between sharp and soft.
    adaptive: bool,
}

struct SpriteCache {
    px_bits: u64,
    fonts: u64,
    base_tex: egui::TextureHandle,
    base_bounds: figcraft_geom::Rect,
    items: Vec<SpriteItem>,
}

struct SpriteItem {
    spec: SpriteSpec,
    tex: egui::TextureHandle,
    origin: (f64, f64),
    scale: f64,
}

/// Tests: counts which rendering tier Smart Animate used across frames.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SmartStats {
    pub(super) sprite_builds: usize,
    pub(super) sprite_frames: usize,
    pub(super) retained_full: usize,
    pub(super) retained_partial: usize,
    pub(super) retained_reused: usize,
    pub(super) adaptive_frames: usize,
}

struct SmartCtx<'a> {
    painter: &'a egui::Painter,
    ctx: &'a egui::Context,
    layout: &'a Layout,
    px: f64,
    ppp: f64,
    live: figcraft_render::Live,
    e: f64,
}

/// One frame of a Smart Animate at eased progress `e`, drawn from both screens; whether it drew.
///
/// Chooses the sharpest path that stays within the frame budget:
/// 1. GPU layer sprites (base + rigid sprites rendered once at native scale, composited per frame).
/// 2. Retained dirty-rect patching (only changed layer areas re-rasterised and uploaded).
/// 3. Adaptive-resolution full-frame fallback (when a full redraw exceeds [`ANIM_FRAME_MS`]).
fn smart_frame(p: &mut Presenter, painter: &egui::Painter, ctx: &egui::Context, l: &Layout, e: f64, now: f64) -> bool {
    let Some(mut anim) = p.anim.take() else { return false };
    let drawn = run_smart(p, &mut anim, painter, ctx, l, e, now);
    p.anim = Some(anim);
    drawn
}

fn run_smart(p: &mut Presenter, anim: &mut Anim, painter: &egui::Painter, ctx: &egui::Context, l: &Layout, e: f64, now: f64) -> bool {
    let ppp = f64::from(ctx.pixels_per_point());
    let px = l.scale * ppp;
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();
    let rebuild = anim.smart.as_ref().is_none_or(|c| c.rev != p.rev || c.to_frame != p.current);
    if rebuild {
        let plan = SmartPlan::new(&anim.from_doc, anim.from_frame, &l.disp, p.current);
        anim.smart = Some(Box::new(SmartCache {
            rev: p.rev,
            to_frame: p.current,
            plan,
            sprites: None,
            retained: figcraft_render::Retained::default(),
            retained_tex: None,
            adaptive: false,
        }));
    }
    let Some(cache) = anim.smart.as_deref_mut() else { return false };

    // Animated GIFs and code shaders play on through the transition, as on the screen it lands on.
    let (live, clock) = p.frame_clock(ctx, &cache.plan.base, p.current, now);
    // When nothing on the frame reads time or pointer, pass a constant `Live` so `Retained` does
    // not invalidate its cached pixels on every tick.
    let live = if clock.is_some() { live } else { figcraft_render::Live::default() };
    let sc = SmartCtx { painter, ctx, layout: l, px, ppp, live, e };

    #[cfg(test)]
    let forced_cost = p.anim_cost.is_some();
    #[cfg(not(test))]
    let forced_cost = false;

    let mut drawn = false;
    let mut drawn_visible = false;
    let mut used_adaptive = false;
    let mut retained_full_after_first = false;

    // Tier 1 (Step 2): GPU layer sprites (0 CPU rasterisation after frame 0).
    if !forced_cost && !cache.adaptive && clock.is_none() && cache.plan.sprites.is_some() {
        let built_now = draw_sprites(cache, p.current, &sc, &mut drawn_visible);
        if let Some(built) = built_now {
            drawn = true;
            #[cfg(test)]
            {
                if built {
                    p.smart_stats.sprite_builds += 1;
                }
                p.smart_stats.sprite_frames += 1;
            }
            let _ = built;
        }
    }

    // Tier 2 (Step 1): retained dirty-rect patching at native resolution.
    if !drawn
        && !forced_cost
        && !cache.adaptive
        && let Some(work) = draw_retained(cache, p.current, &sc, &mut drawn_visible)
    {
        drawn = true;
        #[cfg(test)]
        match work {
            figcraft_render::Work::Reused => p.smart_stats.retained_reused += 1,
            figcraft_render::Work::Partial { .. } => p.smart_stats.retained_partial += 1,
            figcraft_render::Work::Full => p.smart_stats.retained_full += 1,
        }
        if anim.shown && work == figcraft_render::Work::Full {
            retained_full_after_first = true;
        }
    }

    // Tier 3: adaptive-resolution full-frame fallback.
    let detail = p.anim_detail;
    if !drawn {
        used_adaptive = true;
        drawn = draw_adaptive(p, cache, &sc, detail, &mut drawn_visible);
        #[cfg(test)]
        if drawn {
            p.smart_stats.adaptive_frames += 1;
        }
    }

    if drawn && drawn_visible && e > 0.0 {
        p.visible_frame = Some(p.current);
    }

    #[cfg(not(target_arch = "wasm32"))]
    let ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
    #[cfg(target_arch = "wasm32")]
    let ms: Option<f64> = None;
    #[cfg(test)]
    let ms = p.anim_cost.map(|cost| cost(detail)).or(ms);

    if let Some(ms) = ms {
        p.render_ms = ms;
        if used_adaptive {
            p.anim_detail = next_anim_detail(detail, ms);
        } else if retained_full_after_first && ms > ANIM_FRAME_MS {
            cache.adaptive = true;
            p.anim_detail = next_anim_detail(1.0, ms);
        }
    }

    // The transition starts once its first frame is ready: the time that frame took (with the work
    // of the click that started it) would otherwise be cut from the start of the motion, where a
    // spring moves fastest. A drag sets its own progress.
    if !anim.shown {
        anim.shown = true;
        if anim.follow.is_none()
            && let Some(ms) = ms
        {
            anim.start = now + ms / 1000.0;
        }
    }
    drawn
}

/// Build (if needed) and draw the GPU sprite tier; returns `Some(built_this_frame)` on success.
fn draw_sprites(cache: &mut SmartCache, current: NodeId, sc: &SmartCtx<'_>, visible: &mut bool) -> Option<bool> {
    let specs = cache.plan.sprites.as_deref()?;
    let fonts = figcraft_text::layout_generation();
    let px_bits = sc.px.to_bits();
    let mut built = false;
    let valid = cache.sprites.as_ref().is_some_and(|s| s.px_bits == px_bits && s.fonts == fonts);
    if !valid {
        cache.sprites = Some(build_sprites(&cache.plan, specs, current, sc, fonts)?);
        built = true;
    }
    let sprites = cache.sprites.as_ref()?;
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    let base_rect = sc.layout.place.rect(sprites.base_bounds);
    let shift = to_pixel(base_rect.min, sc.ppp);
    let whole = sized(base_rect.translate(shift), &sprites.base_tex, sc.ppp);
    let clip = sc.painter.with_clip_rect(sc.layout.screen);
    clip.image(sprites.base_tex.id(), whole, uv, Color32::WHITE);
    *visible = clip.clip_rect().intersect(whole).is_positive();

    for item in &sprites.items {
        let (delta, alpha) = item.spec.eval(cache.plan.tw, cache.plan.tw_inv, sc.e);
        if alpha <= 1e-4 {
            continue;
        }
        let [tw_px, th_px] = item.tex.size();
        if tw_px == 0 || th_px == 0 {
            continue;
        }
        let (x0, y0) = item.origin;
        let (x1, y1) = (x0 + tw_px as f64 / item.scale, y0 + th_px as f64 / item.scale);
        let corners = [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)];
        let uvs = [pos2(0.0, 0.0), pos2(1.0, 0.0), pos2(1.0, 1.0), pos2(0.0, 1.0)];
        let tint = Color32::WHITE.gamma_multiply(alpha);
        let mut mesh = egui::Mesh::with_texture(item.tex.id());
        for (c, uv_pt) in corners.into_iter().zip(uvs) {
            let p = delta * c;
            let pos = sc.layout.place.pt(p.x, p.y) + shift;
            mesh.vertices.push(egui::epaint::Vertex { pos, uv: uv_pt, color: tint });
        }
        mesh.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
        let clip = item.spec.clip_page.map_or(sc.layout.screen, |c| sc.layout.screen.intersect(sc.layout.place.rect(c).translate(shift)));
        if clip.is_positive() {
            sc.painter.with_clip_rect(clip).add(egui::Shape::mesh(mesh));
        }
    }
    Some(built)
}

fn build_sprites(plan: &SmartPlan, specs: &[SpriteSpec], current: NodeId, sc: &SmartCtx<'_>, fonts: u64) -> Option<SpriteCache> {
    let page = plan.base.page_of(current)?;
    let base_bounds = figcraft_render::export_bounds(&plan.base, current)?;
    let base_scale = texture_scale(sc.ctx, base_bounds, sc.px);
    let (bw, bh) = figcraft_render::area_pixels(base_bounds, base_scale);
    let view = figcraft_render::View { origin: (base_bounds.x0, base_bounds.y0), scale: base_scale, width: bw as u32, height: bh as u32 };
    let skip: Vec<NodeId> = specs.iter().map(|s| s.id).collect();
    let opts = figcraft_render::Options { background: None, solo: Some(current), skip, live: sc.live, ..figcraft_render::Options::default() };
    let base_pix = figcraft_render::render_view(&plan.base, page, &view, &opts)?;
    let base_img = crate::render_worker::screen_image(&base_pix, plan.base.color_profile);
    let base_tex = sc.ctx.load_texture("present-anim-base", base_img, egui::TextureOptions::LINEAR);

    let mut items = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let mut sprite_doc = plan.base.clone();
        if let Some(m) = sprite_doc.node_mut(spec.id) {
            m.opacity = 1.0;
        }
        let sb = figcraft_render::export_bounds(&sprite_doc, spec.id)?;
        let s_scale = texture_scale(sc.ctx, sb, base_scale * spec.scale_boost);
        let pix = figcraft_render::render_node_at(&sprite_doc, spec.id, s_scale, sc.live)?;
        let img = crate::render_worker::screen_image(&pix, sprite_doc.color_profile);
        let tex = sc.ctx.load_texture(format!("present-anim-sprite-{idx}"), img, egui::TextureOptions::LINEAR);
        items.push(SpriteItem { spec: *spec, tex, origin: (sb.x0, sb.y0), scale: s_scale });
    }
    Some(SpriteCache { px_bits: sc.px.to_bits(), fonts, base_tex, base_bounds, items })
}

/// Render and draw through the retained dirty-rect renderer; returns the work done on success.
fn draw_retained(cache: &mut SmartCache, current: NodeId, sc: &SmartCtx<'_>, visible: &mut bool) -> Option<figcraft_render::Work> {
    let tmp = Arc::new(cache.plan.eval(sc.e));
    let page = tmp.page_of(current)?;
    let bounds = figcraft_render::export_bounds(&tmp, current)?;
    let scale = texture_scale(sc.ctx, bounds, sc.px);
    let (w, h) = figcraft_render::area_pixels(bounds, scale);
    let view = figcraft_render::View { origin: (bounds.x0, bounds.y0), scale, width: w as u32, height: h as u32 };
    let opts = figcraft_render::Options { background: None, solo: Some(current), live: sc.live, ..figcraft_render::Options::default() };
    let (snapped, _, work) = cache.retained.render(&tmp, page, &view, &opts)?;
    let pix = cache.retained.image()?;
    let size = [pix.width() as usize, pix.height() as usize];
    let profile = tmp.color_profile;

    let same_size = cache.retained_tex.as_ref().is_some_and(|t| t.size() == size);
    let uploaded_partial = if same_size && work == figcraft_render::Work::Reused {
        true
    } else if same_size
        && matches!(work, figcraft_render::Work::Partial { .. })
        && let Some(areas) = cache.retained.patched()
        && let Some(patches) = crate::render_worker::screen_patches(pix, areas, profile)
        && let Some(t) = cache.retained_tex.as_mut()
    {
        for (at, part) in patches {
            t.set_partial(at, part, egui::TextureOptions::LINEAR);
        }
        true
    } else {
        false
    };

    if !uploaded_partial {
        let img = crate::render_worker::screen_image(pix, profile);
        match &mut cache.retained_tex {
            Some(t) => t.set(img, egui::TextureOptions::LINEAR),
            None => cache.retained_tex = Some(sc.ctx.load_texture("present-anim-retained", img, egui::TextureOptions::LINEAR)),
        }
    }

    let tex = cache.retained_tex.as_ref()?;
    let sb = figcraft_geom::Rect::new(
        snapped.origin.0,
        snapped.origin.1,
        snapped.origin.0 + f64::from(snapped.width) / snapped.scale,
        snapped.origin.1 + f64::from(snapped.height) / snapped.scale,
    );
    let r = sc.layout.place.rect(sb);
    let shift = to_pixel(r.min, sc.ppp);
    let r = sized(r.translate(shift), tex, sc.ppp);
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    let clip = sc.painter.with_clip_rect(sc.layout.screen);
    clip.image(tex.id(), r, uv, Color32::WHITE);
    *visible = clip.clip_rect().intersect(r).is_positive();
    Some(work)
}

/// Full-frame adaptive-resolution fallback (used when full redraws exceed [`ANIM_FRAME_MS`]).
fn draw_adaptive(p: &mut Presenter, cache: &SmartCache, sc: &SmartCtx<'_>, detail: f64, visible: &mut bool) -> bool {
    let tmp = cache.plan.eval(sc.e);
    let Some(b) = figcraft_render::export_bounds(&tmp, p.current) else { return false };
    let Some(pix) = figcraft_render::render_node_at(&tmp, p.current, texture_scale(sc.ctx, b, sc.px) * detail, sc.live) else {
        return false;
    };
    let img = crate::render_worker::screen_image(&pix, tmp.color_profile);
    #[cfg(test)]
    p.uploaded.push((None, img.clone()));
    let tex = match &mut p.anim_tex {
        Some(t) => {
            t.set(img, egui::TextureOptions::LINEAR);
            t.clone()
        }
        None => {
            let t = sc.ctx.load_texture("present-anim", img, egui::TextureOptions::LINEAR);
            p.anim_tex = Some(t.clone());
            t
        }
    };
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    let clip = sc.painter.with_clip_rect(sc.layout.screen);
    let rect = sc.layout.place.rect(b);
    clip.image(tex.id(), rect, uv, Color32::WHITE);
    *visible = clip.clip_rect().intersect(rect).is_positive();
    true
}

/// Milliseconds a smart-animate frame may take to build and render, so the transition plays at
/// close to the display's rate with room left for the rest of the frame.
pub(super) const ANIM_FRAME_MS: f64 = 12.0;

/// The lowest fraction of the device resolution a smart-animate frame is rendered at.
pub(super) const ANIM_DETAIL_MIN: f64 = 0.4;

/// The resolution (a fraction of the device's) for the next smart-animate frame, after one at
/// `detail` took `ms`: the rendered area follows the time, so the side scales with its square
/// root towards [`ANIM_FRAME_MS`], never past the device resolution nor below
/// [`ANIM_DETAIL_MIN`]. A frame with no usable time keeps `detail`.
///
/// Only the rasterising shrinks with the resolution: building the in-between screen (matching
/// and tweening the layers) costs the same at any size. When that work alone, or the work left at
/// the floor, is over the budget, the resolution stays at the floor and the frames come less
/// often than the display's rate; the motion still plays in real time, in fewer steps.
pub(super) fn next_anim_detail(detail: f64, ms: f64) -> f64 {
    let detail = if detail.is_finite() { detail.clamp(ANIM_DETAIL_MIN, 1.0) } else { 1.0 };
    if !ms.is_finite() || ms <= 0.0 {
        return detail;
    }
    (detail * (ANIM_FRAME_MS / ms).sqrt()).clamp(ANIM_DETAIL_MIN, 1.0)
}

/// How far `at` is from the nearest device pixel.
fn to_pixel(at: Pos2, ppp: f64) -> Vec2 {
    let ppp = ppp as f32;
    (at.to_vec2() * ppp).round() / ppp - at.to_vec2()
}

/// `r` at the size of texture `tex` when that holds one pixel per device pixel (its sides round
/// up), so drawn from a whole device pixel linear filtering copies its pixels instead of blending
/// neighbours, as the canvas does (#3049). Else `r` (a capped texture).
fn sized(r: Rect, tex: &egui::TextureHandle, ppp: f64) -> Rect {
    let size = tex.size_vec2() / ppp as f32;
    let over = (size - r.size()) * ppp as f32;
    if over.min_elem() > -1e-3 && over.max_elem() < 1.0 { Rect::from_min_size(r.min, size) } else { r }
}

/// The parts of `clip` outside `hole` (up to four disjoint rectangles; `clip` itself with no hole).
pub(super) fn base_parts(clip: Rect, hole: Option<Rect>) -> Vec<Rect> {
    let Some(h) = hole.filter(|h| h.is_positive()) else {
        return vec![clip];
    };
    let h = h.intersect(clip);
    if !h.is_positive() {
        return vec![clip];
    }
    [
        Rect::from_min_max(clip.min, egui::pos2(clip.max.x, h.min.y)),
        Rect::from_min_max(egui::pos2(clip.min.x, h.max.y), clip.max),
        Rect::from_min_max(egui::pos2(clip.min.x, h.min.y), egui::pos2(h.min.x, h.max.y)),
        Rect::from_min_max(egui::pos2(h.max.x, h.min.y), egui::pos2(clip.max.x, h.max.y)),
    ]
    .into_iter()
    .filter(|r| r.is_positive())
    .collect()
}

/// Whether two views of the page are the same up to the rounding of converting them back from the
/// screen.
fn same_view(a: figcraft_geom::Rect, b: figcraft_geom::Rect) -> bool {
    const EPS: f64 = 1e-3;
    (a.x0 - b.x0).abs() < EPS && (a.y0 - b.y0).abs() < EPS && (a.x1 - b.x1).abs() < EPS && (a.y1 - b.y1).abs() < EPS
}

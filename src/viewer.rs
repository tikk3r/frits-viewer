use crate::fits_loader::{
    clamp_region, region_is_within, sampling_stride, FitsSource, FitsTile, ImageRegion,
};
use gpui::{
    div, fill, img, point, prelude::*, px, relative, rgb, rgba, size, App, Bounds, ClickEvent,
    ClipboardItem, Context, Element, ElementId, ElementInputHandler, Entity, EntityInputHandler,
    FocusHandle, GlobalElementId, InspectorElementId, IntoElement, KeyDownEvent, LayoutId,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, PaintQuad,
    PathPromptOptions, Pixels, Point, Render, RenderImage, ScrollDelta, ScrollWheelEvent,
    ShapedLine, SharedString, Style, StyledImage, TextRun, Timer, UTF16Selection, Window,
};
use image::{Frame, ImageBuffer, Rgba};
use smallvec::SmallVec;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

const VIEWPORT_REGION_SCALE: f32 = 1.5;
const HISTOGRAM_BINS: usize = 64;
const MIN_ZOOM: f32 = 1e-12;
const MAX_ZOOM: f32 = 1e12;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PanelTab {
    Viewport,
    Header,
}

#[derive(Clone, Copy)]
enum FrameAction {
    New,
    Extract,
    Save,
    Delete,
    Previous,
    Next,
    TileView,
    SingleView,
    MultiImage,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    Single,
    Columns,
    Rows,
    MultiImage,
}

#[derive(Clone, Copy)]
enum LockKind {
    Wcs,
    Scale,
}

#[derive(Clone, Copy)]
enum LimitPreset {
    MinMax,
    LocalCut,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LimitField {
    Low,
    High,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StretchMode {
    Linear,
    Log,
    Asinh,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorMap {
    Gray,
    Ds9A,
}

fn visible_y_center(height: usize, pan_y: f32, scale: f32) -> f32 {
    height as f32 / 2.0 + pan_y / scale
}

fn tile_y_offset(height: usize, region: ImageRegion, scale: f32, pan_y: f32) -> f32 {
    (height as f32 / 2.0 - region.y as f32 - region.height as f32 / 2.0) * scale + pan_y
}

struct CursorReadout {
    pixel: (usize, usize),
    world: Option<(f64, f64)>,
    value: Option<f64>,
}

pub struct ViewerFrame {
    id: u64,
    source: Option<Arc<FitsSource>>,
    render_image: Option<Arc<RenderImage>>,
    image_info: Option<(usize, usize)>,
    // ken: one FITS region resident; shortcut: cache tiles if repeated-pan rereads are measured.
    tile_region: Option<ImageRegion>,
    tile_stride: Option<(usize, usize)>,
    tile_sample_size: Option<(usize, usize)>,
    tile_values: Option<Vec<f64>>,
    histogram: Vec<usize>,
    histogram_range: (f64, f64),
    histogram_pending: bool,
    histogram_generation: u64,
    header: Vec<String>,
    stretch_mode: StretchMode,
    color_map: ColorMap,
    stretch_limits: (f64, f64),
    min_max_scanning: bool,
    low_limit_text: String,
    high_limit_text: String,
    fit_basis: (usize, usize),
    fit_scale: f32,
    zoom: f32,
    pan: (f32, f32),
    generation: u64,
    file_generation: u64,
    loading_region: Option<(ImageRegion, f32)>,
    pending_region: Option<(ImageRegion, f32)>,
    loading_file: bool,
    error_msg: Option<String>,
}

impl ViewerFrame {
    fn new(id: u64) -> Self {
        Self {
            id,
            source: None,
            render_image: None,
            image_info: None,
            tile_region: None,
            tile_stride: None,
            tile_sample_size: None,
            tile_values: None,
            histogram: vec![0; HISTOGRAM_BINS],
            histogram_range: (0.0, 1.0),
            histogram_pending: false,
            histogram_generation: 0,
            header: Vec::new(),
            stretch_mode: StretchMode::Linear,
            color_map: ColorMap::Gray,
            stretch_limits: (0.0, 1.0),
            min_max_scanning: false,
            low_limit_text: "0".into(),
            high_limit_text: "1".into(),
            fit_basis: (0, 0),
            fit_scale: 1.0,
            zoom: 1.0,
            pan: (0.0, 0.0),
            generation: 0,
            file_generation: 0,
            loading_region: None,
            pending_region: None,
            loading_file: false,
            error_msg: None,
        }
    }

    fn install_tile(&mut self, tile: FitsTile) {
        self.tile_region = Some(tile.region);
        self.tile_stride = Some((tile.stride_x, tile.stride_y));
        self.tile_sample_size = Some((tile.sample_width, tile.sample_height));
        self.tile_values = Some(tile.values);
        self.rebuild_tile_image();
    }

    fn rebuild_tile_image(&mut self) {
        let (Some(values), Some((width, height))) = (&self.tile_values, self.tile_sample_size)
        else {
            self.render_image = None;
            return;
        };
        let pixels = stretch_pixels(
            values,
            width,
            height,
            self.stretch_limits,
            self.stretch_mode,
            self.color_map,
        );
        let image: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_raw(width as u32, height as u32, pixels)
                .expect("pixel buffer size mismatch");
        let frames: SmallVec<[Frame; 1]> = SmallVec::from_elem(Frame::new(image), 1);
        self.render_image = Some(Arc::new(RenderImage::new(frames)));
    }

    fn region_for_viewport(&self, viewport: (f32, f32), margin: f32) -> Option<ImageRegion> {
        let (width, height) = self.image_info?;
        let scale = self.fit_scale * self.zoom;
        let center_x = width as f32 / 2.0 - self.pan.0 / scale;
        let center_y = visible_y_center(height, self.pan.1, scale);
        let half_width = viewport.0 / (2.0 * scale) * margin;
        let half_height = viewport.1 / (2.0 * scale) * margin;
        Some(clamp_region(
            center_x - half_width,
            center_y - half_height,
            center_x + half_width,
            center_y + half_height,
            width,
            height,
        ))
    }

    fn needs_region(&self, region: ImageRegion, display_scale: f32) -> bool {
        let (Some(_source), Some(current)) = (&self.source, self.tile_region) else {
            return false;
        };
        if !region_is_within(region, current) {
            return true;
        }
        let needed_stride = (
            sampling_stride(region.width, display_scale),
            sampling_stride(region.height, display_scale),
        );
        if self.tile_stride != Some(needed_stride) {
            return true;
        }
        (region.width as u128 * region.height as u128)
            < (current.width as u128 * current.height as u128 * 55 / 100)
    }
}

pub struct FitsViewer {
    frames: Vec<ViewerFrame>,
    active_frame_index: usize,
    next_frame_id: u64,
    view_mode: ViewMode,
    wcs_lock: bool,
    scale_lock: bool,
    panel_tab: PanelTab,
    active_limit: Option<LimitField>,
    limit_cursor: usize,
    limit_selection: Option<Range<usize>>,
    limit_selection_anchor: Option<usize>,
    low_focus_handle: FocusHandle,
    high_focus_handle: FocusHandle,
    selecting_limit: bool,
    low_last_layout: Option<ShapedLine>,
    high_last_layout: Option<ShapedLine>,
    low_last_bounds: Option<Bounds<Pixels>>,
    high_last_bounds: Option<Bounds<Pixels>>,
    viewport_size: (f32, f32),
    last_mouse: Option<(f32, f32)>,
    pan_dragging: bool,
    pan_drag_frame_id: Option<u64>,
    cursor_view: Option<(f32, f32)>,
    cursor_readout: Option<CursorReadout>,
    view_error: Option<String>,
}

impl std::ops::Deref for FitsViewer {
    type Target = ViewerFrame;

    fn deref(&self) -> &Self::Target {
        &self.frames[self.active_frame_index]
    }
}

impl std::ops::DerefMut for FitsViewer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.frames[self.active_frame_index]
    }
}

impl FitsViewer {
    pub fn new(cx: &mut Context<Self>) -> Self {
        Self {
            frames: vec![ViewerFrame::new(0)],
            active_frame_index: 0,
            next_frame_id: 1,
            view_mode: ViewMode::Single,
            wcs_lock: false,
            scale_lock: false,
            panel_tab: PanelTab::Viewport,
            active_limit: None,
            limit_cursor: 0,
            limit_selection: None,
            limit_selection_anchor: None,
            low_focus_handle: cx.focus_handle(),
            high_focus_handle: cx.focus_handle(),
            selecting_limit: false,
            low_last_layout: None,
            high_last_layout: None,
            low_last_bounds: None,
            high_last_bounds: None,
            viewport_size: (0.0, 0.0),
            last_mouse: None,
            pan_dragging: false,
            pan_drag_frame_id: None,
            cursor_view: None,
            cursor_readout: None,
            view_error: None,
        }
    }

    fn extract_active_region(&mut self, cx: &mut Context<Self>) {
        let (Some(source), Some(region)) = (
            self.source.clone(),
            self.region_for_viewport(self.viewport_size, 1.0),
        ) else {
            return;
        };
        let id = self.next_frame_id;
        self.next_frame_id = self.next_frame_id.wrapping_add(1);
        let mut frame = ViewerFrame::new(id);
        frame.loading_file = true;
        self.frames.push(frame);
        self.switch_frame(self.frames.len() - 1, cx);
        let viewport = self.viewport_size;
        cx.spawn(async move |entity, cx| {
            let task = cx.background_executor().spawn(async move {
                let path = source.extract_region(region)?;
                let source = Arc::new(FitsSource::open(path)?);
                let full = source.initial_region();
                let scale = (viewport.0 / full.width as f32)
                    .min(viewport.1 / full.height as f32)
                    .min(1.0);
                let tile = source.read_region(full, scale)?;
                anyhow::Ok((source, tile, full, scale))
            });
            let result = task.await;
            let _ = entity.update(cx, |this, cx| {
                if let Some(frame) = this.frames.iter_mut().find(|frame| frame.id == id) {
                    match result {
                        Ok((source, tile, region, scale)) => {
                            frame.header = source.header.clone();
                            frame.image_info = Some((source.width, source.height));
                            frame.fit_basis = (region.width, region.height);
                            frame.fit_scale = scale;
                            frame.stretch_limits = source.stretch;
                            frame.low_limit_text = format_limit(source.stretch.0);
                            frame.high_limit_text = format_limit(source.stretch.1);
                            frame.source = Some(source);
                            frame.install_tile(tile);
                            frame.loading_file = false;
                        }
                        Err(e) => {
                            frame.loading_file = false;
                            frame.error_msg = Some(format!("Extraction failed: {e}"));
                        }
                    }
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn save_active_frame(&mut self, cx: &mut Context<Self>) {
        let Some(source) = self.source.clone() else {
            return;
        };
        let directory = source
            .path()
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .to_path_buf();
        let suggested = source
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned);
        let picker = cx.prompt_for_new_path(&directory, suggested.as_deref());
        cx.spawn(async move |entity, cx| {
            let path = match picker.await {
                Ok(Ok(Some(path))) => path,
                _ => return,
            };
            let result = cx
                .background_executor()
                .spawn(async move {
                    std::fs::copy(source.path(), path)
                        .map(|_| ())
                        .map_err(anyhow::Error::from)
                })
                .await;
            if let Err(error) = result {
                let _ = entity.update(cx, |this, cx| {
                    this.error_msg = Some(format!("Save failed: {error}"));
                    cx.notify();
                });
            }
        })
        .detach();
    }

    fn show_multi_image(&mut self, cx: &mut Context<Self>) {
        let loaded = self
            .frames
            .iter()
            .filter(|frame| frame.source.is_some())
            .collect::<Vec<_>>();
        if loaded.len() < 2 {
            self.view_error = Some("Load at least two FITS images first".into());
            cx.notify();
            return;
        }
        let Some(reference_frame) = self.multi_image_reference(None) else {
            self.view_error = Some("Multi-image view requires WCS on every loaded image".into());
            cx.notify();
            return;
        };
        let reference = reference_frame.source.as_ref().unwrap().wcs.as_ref().unwrap();
        if loaded.iter().any(|frame| {
            frame
                .source
                .as_ref()
                .and_then(|source| source.wcs.as_ref())
                .and_then(|wcs| wcs.overlay_mapping(reference))
                .is_none()
        }) {
            self.view_error =
                Some("Loaded images have incompatible WCS grids for an unwarped overlay".into());
            cx.notify();
            return;
        }
        let reference_id = reference_frame.id;
        self.view_mode = ViewMode::MultiImage;
        self.view_error = None;
        self.sync_wcs_lock_from(reference_id, cx);
        self.refresh_view_histogram();
        cx.notify();
    }

    fn multi_image_reference(&self, exclude_id: Option<u64>) -> Option<&ViewerFrame> {
        self.frames
            .iter()
            .filter(|frame| {
                Some(frame.id) != exclude_id
                    && frame
                        .source
                        .as_ref()
                        .and_then(|source| source.wcs.as_ref())
                        .is_some()
            })
            .max_by(|left, right| {
                let field_area = |frame: &ViewerFrame| {
                    let (width, height) = frame.image_info?;
                    let wcs = frame.source.as_ref()?.wcs.as_ref()?;
                    Some(
                        width as f64
                            * wcs.pixel_scale_x()
                            * height as f64
                            * wcs.pixel_scale_y(),
                    )
                };
                field_area(left)
                    .unwrap_or(0.0)
                    .total_cmp(&field_area(right).unwrap_or(0.0))
            })
    }

    fn multi_image_pixel_at(&self, cursor: (f32, f32)) -> Option<(u64, usize, usize)> {
        let reference = self.multi_image_reference(None)?;
        let (width, height) = reference.image_info?;
        let reference_wcs = reference.source.as_ref()?.wcs.as_ref()?;
        let scale = reference.fit_scale * reference.zoom;
        if scale <= 0.0 || !scale.is_finite() {
            return None;
        }
        let x = width as f32 / 2.0 + (cursor.0 - reference.pan.0) / scale;
        let y = height as f32 - (height as f32 / 2.0 + (cursor.1 - reference.pan.1) / scale);

        self.frames.iter().rev().find_map(|frame| {
            let (frame_width, frame_height) = frame.image_info?;
            let wcs = frame.source.as_ref()?.wcs.as_ref()?;
            let (offset_x, offset_y, scale_x, scale_y) = wcs.overlay_mapping(reference_wcs)?;
            let pixel_x = ((x as f64 - offset_x) / scale_x - 0.5).floor();
            let pixel_y = ((y as f64 - offset_y) / scale_y - 0.5).floor();
            (pixel_x >= 0.0
                && pixel_x < frame_width as f64
                && pixel_y >= 0.0
                && pixel_y < frame_height as f64)
                .then_some((frame.id, pixel_x as usize, pixel_y as usize))
        })
    }

    fn multi_visible_region(&self, frame_index: usize) -> Option<ImageRegion> {
        self.multi_region_for_viewport(frame_index, 1.0)
    }

    fn multi_region_for_viewport(
        &self,
        frame_index: usize,
        margin: f32,
    ) -> Option<ImageRegion> {
        let reference = self.multi_image_reference(None)?;
        let reference_wcs = reference.source.as_ref()?.wcs.as_ref()?;
        let frame = self.frames.get(frame_index)?;
        let (width, height) = frame.image_info?;
        let wcs = frame.source.as_ref()?.wcs.as_ref()?;
        let (offset_x, offset_y, scale_x, scale_y) = wcs.overlay_mapping(reference_wcs)?;
        let (reference_width, reference_height) = reference.image_info?;
        let reference_scale = reference.fit_scale * reference.zoom;
        if reference_scale <= 0.0 || !reference_scale.is_finite() {
            return None;
        }
        let center_x = reference_width as f64 / 2.0 - reference.pan.0 as f64 / reference_scale as f64;
        let center_y = reference_height as f64 / 2.0 + reference.pan.1 as f64 / reference_scale as f64;
        let half_width = self.viewport_size.0 as f64 * margin as f64
            / (2.0 * reference_scale as f64);
        let half_height = self.viewport_size.1 as f64 * margin as f64
            / (2.0 * reference_scale as f64);
        let x0 = ((center_x - half_width - offset_x) / scale_x).max(0.0);
        let x1 = ((center_x + half_width - offset_x) / scale_x).min(width as f64);
        let y0 = ((center_y - half_height - offset_y) / scale_y).max(0.0);
        let y1 = ((center_y + half_height - offset_y) / scale_y).min(height as f64);
        if ![x0, x1, y0, y1].into_iter().all(f64::is_finite) || x0 >= x1 || y0 >= y1 {
            return None;
        }
        Some(clamp_region(
            x0 as f32,
            y0 as f32,
            x1 as f32,
            y1 as f32,
            width,
            height,
        ))
    }

    fn refresh_view_histogram(&mut self) {
        if self.view_mode != ViewMode::MultiImage {
            self.refresh_histogram();
            return;
        }
        let regions = self
            .frames
            .iter()
            .enumerate()
            .filter_map(|(index, frame)| {
                Some((
                    frame.tile_values.as_deref()?,
                    frame.tile_sample_size?,
                    frame.tile_region?,
                    frame.tile_stride?,
                    self.multi_visible_region(index)?,
                ))
            })
            .collect::<Vec<_>>();
        let (histogram, range) = histogram_regions_bins(&regions, HISTOGRAM_BINS);
        let frame = &mut self.frames[self.active_frame_index];
        frame.histogram = histogram;
        frame.histogram_range = range;
    }

    pub fn open_command_line_paths(
        &mut self,
        paths: Vec<std::path::PathBuf>,
        viewport: (f32, f32),
        cx: &mut Context<Self>,
    ) {
        if !paths.is_empty() {
            self.frames.clear();
            self.active_frame_index = 0;
        }
        for path in paths {
            let id = self.next_frame_id;
            self.next_frame_id = self.next_frame_id.wrapping_add(1);
            let mut frame = ViewerFrame::new(id);
            frame.loading_file = true;
            self.frames.push(frame);
            cx.spawn(async move |entity, cx| {
                let task = cx.background_executor().spawn(async move {
                    let source = Arc::new(FitsSource::open(path)?);
                    let region = source.initial_region();
                    let fit_scale = (viewport.0 / region.width as f32)
                        .min(viewport.1 / region.height as f32)
                        .min(1.0);
                    let tile = source.read_region(region, fit_scale)?;
                    anyhow::Ok((source, tile, region, fit_scale))
                });
                let result = task.await;
                let _ = entity.update(cx, |this, cx| {
                    if let Some(frame) = this.frames.iter_mut().find(|frame| frame.id == id) {
                        match result {
                            Ok((source, tile, region, fit_scale)) => {
                                let mut limits = source.stretch;
                                if limits.1 <= limits.0 {
                                    limits.1 = limits.0 + limits.0.abs().max(1.0) * 1e-10;
                                }
                                frame.header = source.header.clone();
                                frame.image_info = Some((source.width, source.height));
                                frame.fit_basis = (region.width, region.height);
                                frame.fit_scale = fit_scale;
                                frame.stretch_limits = limits;
                                frame.low_limit_text = format_limit(limits.0);
                                frame.high_limit_text = format_limit(limits.1);
                                frame.source = Some(source);
                                frame.install_tile(tile);
                                frame.loading_file = false;
                            }
                            Err(error) => {
                                frame.loading_file = false;
                                frame.error_msg = Some(format!("Failed to load: {error}"));
                            }
                        }
                        cx.notify();
                    }
                });
            })
            .detach();
        }
        if self.frames.len() > 1 {
            self.switch_frame(self.frames.len() - 1, cx);
        }
    }

    fn new_frame(&mut self, cx: &mut Context<Self>) {
        let id = self.next_frame_id;
        self.next_frame_id = self.next_frame_id.wrapping_add(1);
        let (limits, mode) = self.scale_reference();
        let mut frame = ViewerFrame::new(id);
        if self.scale_lock {
            frame.stretch_limits = limits;
            frame.stretch_mode = mode;
            frame.low_limit_text = format_limit(limits.0);
            frame.high_limit_text = format_limit(limits.1);
        }
        self.frames.push(frame);
        self.switch_frame(self.frames.len() - 1, cx);
    }

    fn delete_active_frame(&mut self, cx: &mut Context<Self>) {
        if self.frames.len() == 1 {
            let id = self.next_frame_id;
            self.next_frame_id = self.next_frame_id.wrapping_add(1);
            self.frames[0] = ViewerFrame::new(id);
            self.active_frame_index = 0;
        } else {
            self.generation = self.generation.wrapping_add(1);
            self.frames.remove(self.active_frame_index);
            self.active_frame_index = self.active_frame_index.min(self.frames.len() - 1);
        }
        self.reset_active_frame(cx);
    }

    fn switch_frame(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.frames.len() || index == self.active_frame_index {
            return;
        }
        self.generation = self.generation.wrapping_add(1);
        self.loading_region = None;
        self.pending_region = None;
        self.histogram_pending = false;
        self.histogram_generation = self.histogram_generation.wrapping_add(1);
        self.active_frame_index = index;
        self.reset_active_frame(cx);
        if self.wcs_lock {
            self.sync_wcs_lock_from(self.id, cx);
        }
    }

    fn activate_frame_id(&mut self, frame_id: u64, cx: &mut Context<Self>) -> Option<usize> {
        let index = self.frames.iter().position(|frame| frame.id == frame_id)?;
        self.switch_frame(index, cx);
        Some(index)
    }

    fn toggle_wcs_lock(&mut self, cx: &mut Context<Self>) {
        self.wcs_lock = !self.wcs_lock;
        if self.wcs_lock {
            self.sync_wcs_lock_from(self.id, cx);
        }
        cx.notify();
    }

    fn toggle_scale_lock(&mut self, cx: &mut Context<Self>) {
        self.scale_lock = !self.scale_lock;
        if self.scale_lock {
            let (limits, mode) = self.scale_reference();
            self.apply_scale_to_all(limits, mode);
            self.low_limit_text = format_limit(limits.0);
            self.high_limit_text = format_limit(limits.1);
        }
        self.active_limit = None;
        self.limit_selection = None;
        self.limit_selection_anchor = None;
        cx.notify();
    }

    fn scale_reference(&self) -> ((f64, f64), StretchMode) {
        let active = &self.frames[self.active_frame_index];
        let frame = if active.image_info.is_some() {
            active
        } else {
            self.frames
                .iter()
                .find(|frame| frame.image_info.is_some())
                .unwrap_or(active)
        };
        (frame.stretch_limits, frame.stretch_mode)
    }

    fn apply_scale_to_all(&mut self, limits: (f64, f64), mode: StretchMode) {
        let active_index = self.active_frame_index;
        for (index, frame) in self.frames.iter_mut().enumerate() {
            frame.stretch_limits = limits;
            frame.stretch_mode = mode;
            if index != active_index {
                frame.low_limit_text = format_limit(limits.0);
                frame.high_limit_text = format_limit(limits.1);
            }
            frame.rebuild_tile_image();
        }
    }

    fn set_stretch_limits(&mut self, limits: (f64, f64), cx: &mut Context<Self>) {
        if !limits.0.is_finite() || !limits.1.is_finite() {
            return;
        }
        let limits = nonzero_limits(limits);
        self.low_limit_text = format_limit(limits.0);
        self.high_limit_text = format_limit(limits.1);
        if self.scale_lock {
            self.apply_scale_to_all(limits, self.stretch_mode);
        } else {
            self.stretch_limits = limits;
            self.rebuild_tile_image();
        }
        cx.notify();
    }

    fn apply_limit_preset(&mut self, preset: LimitPreset, cx: &mut Context<Self>) {
        match preset {
            LimitPreset::MinMax => {
                if self.min_max_scanning {
                    return;
                }
                let Some(source) = self.source.clone() else {
                    return;
                };
                let frame_id = self.id;
                let file_generation = self.file_generation;
                self.min_max_scanning = true;
                self.set_stretch_limits(source.min_max, cx);
                cx.spawn(async move |viewer, cx| {
                    let result = cx
                        .background_executor()
                        .spawn(async move { source.scan_min_max() })
                        .await;
                    let _ = viewer.update(cx, |this, cx| {
                        let Some(frame_index) =
                            this.frames.iter().position(|frame| frame.id == frame_id)
                        else {
                            return;
                        };
                        if this.frames[frame_index].file_generation != file_generation {
                            return;
                        }
                        this.frames[frame_index].min_max_scanning = false;
                        if let Ok(limits) = result {
                            let limits = nonzero_limits(limits);
                            let scale_lock = this.scale_lock;
                            let mode = this.frames[frame_index].stretch_mode;
                            {
                                let frame = &mut this.frames[frame_index];
                                frame.stretch_limits = limits;
                                frame.low_limit_text = format_limit(limits.0);
                                frame.high_limit_text = format_limit(limits.1);
                                if !scale_lock {
                                    frame.rebuild_tile_image();
                                }
                            }
                            if scale_lock {
                                this.apply_scale_to_all(limits, mode);
                            }
                        }
                        cx.notify();
                    });
                })
                .detach();
            }
            LimitPreset::LocalCut if self.tile_values.is_some() => {
                self.refresh_view_histogram();
                if let Some(limits) = self
                    .histogram
                    .iter()
                    .any(|count| *count > 0)
                    .then_some(self.histogram_range)
                {
                    self.set_stretch_limits(limits, cx);
                }
            }
            LimitPreset::LocalCut => {}
        }
    }

    fn reset_active_frame(&mut self, cx: &mut Context<Self>) {
        self.loading_region = None;
        self.pending_region = None;
        self.histogram_pending = false;
        self.histogram_generation = self.histogram_generation.wrapping_add(1);
        self.active_limit = None;
        self.limit_selection = None;
        self.limit_selection_anchor = None;
        self.selecting_limit = false;
        self.last_mouse = None;
        self.pan_dragging = false;
        self.pan_drag_frame_id = None;
        self.cursor_view = None;
        self.cursor_readout = None;
        self.refresh_view_histogram();
        self.refresh_cursor_readout();
        cx.notify();
    }

    fn sync_wcs_lock_from(&mut self, source_id: u64, cx: &mut Context<Self>) {
        let Some(source_index) = self.frames.iter().position(|frame| frame.id == source_id) else {
            return;
        };
        let (world, source_scale, source_screen_scale) = {
            let source = &self.frames[source_index];
            let (Some((width, height)), Some(wcs)) = (
                source.image_info,
                source.source.as_ref().and_then(|s| s.wcs.as_ref()),
            ) else {
                return;
            };
            let scale = source.fit_scale * source.zoom;
            let pixel = (
                width as f64 / 2.0 + 0.5 - source.pan.0 as f64 / scale as f64,
                height as f64 / 2.0 + 0.5 + source.pan.1 as f64 / scale as f64,
            );
            let Some(world) = wcs.pixel_to_world(pixel.0, pixel.1) else {
                return;
            };
            (world, wcs.pixel_scale_x(), scale)
        };
        if source_scale == 0.0 {
            return;
        }

        for frame in &mut self.frames {
            let Some((width, height)) = frame.image_info else {
                continue;
            };
            let Some(wcs) = frame.source.as_ref().and_then(|source| source.wcs.as_ref()) else {
                continue;
            };
            let Some((pixel_x, pixel_y)) = wcs.world_to_pixel(world.0, world.1) else {
                continue;
            };
            let scale = (source_screen_scale as f64 * wcs.pixel_scale_x() / source_scale) as f32;
            if scale <= 0.0 || !scale.is_finite() {
                continue;
            }
            frame.zoom = (scale / frame.fit_scale).clamp(MIN_ZOOM, MAX_ZOOM);
            let scale = frame.fit_scale * frame.zoom;
            frame.pan.0 = (width as f32 / 2.0 + 0.5 - pixel_x as f32) * scale;
            frame.pan.1 = (pixel_y as f32 - height as f32 / 2.0 - 0.5) * scale;
        }

        let requests = if self.view_mode == ViewMode::MultiImage {
            let Some(reference) = self.multi_image_reference(None) else {
                return;
            };
            let Some(reference_wcs) = reference.source.as_ref().and_then(|source| source.wcs.as_ref())
            else {
                return;
            };
            let reference_scale = reference.fit_scale * reference.zoom;
            self.frames
                .iter()
                .enumerate()
                .filter_map(|(index, frame)| {
                    let wcs = frame.source.as_ref()?.wcs.as_ref()?;
                    let (_, _, scale_x, scale_y) = wcs.overlay_mapping(reference_wcs)?;
                    let region = self.multi_region_for_viewport(index, VIEWPORT_REGION_SCALE)?;
                    let scale = reference_scale * scale_x.min(scale_y) as f32;
                    (scale.is_finite() && scale > 0.0).then_some((frame.id, region, scale))
                })
                .collect::<Vec<_>>()
        } else {
            self.frames
                .iter()
                .filter_map(|frame| {
                    Some((
                        frame.id,
                        frame.region_for_viewport(self.viewport_size, VIEWPORT_REGION_SCALE)?,
                        frame.fit_scale * frame.zoom,
                    ))
                })
                .collect::<Vec<_>>()
        };

        for (frame_id, region, scale) in requests {
            self.request_region_for(frame_id, region, scale, cx);
        }
        self.refresh_cursor_readout();
        if !self.histogram_pending {
            self.refresh_view_histogram();
        }
    }

    fn schedule_histogram_update(&mut self, cx: &mut Context<Self>) {
        self.histogram_pending = true;
        self.histogram_generation = self.histogram_generation.wrapping_add(1);
        let generation = self.histogram_generation;
        let frame_id = self.id;
        cx.spawn(async move |entity, cx| {
            Timer::after(Duration::from_millis(180)).await;
            let _ = entity.update(cx, |this, cx| {
                if this.id != frame_id || this.histogram_generation != generation {
                    return;
                }
                if this.pan_dragging {
                    this.schedule_histogram_update(cx);
                } else {
                    this.histogram_pending = false;
                    this.refresh_view_histogram();
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn finish_pan(&mut self, cx: &mut Context<Self>) {
        self.pan_dragging = false;
        self.pan_drag_frame_id = None;
        self.last_mouse = None;
        self.histogram_generation = self.histogram_generation.wrapping_add(1);
        self.histogram_pending = false;
        self.refresh_view_histogram();
        cx.notify();
    }

    fn rebuild_tile_image(&mut self) {
        self.frames[self.active_frame_index].rebuild_tile_image();
    }

    fn set_stretch_mode(&mut self, mode: StretchMode, cx: &mut Context<Self>) {
        self.active_limit = None;
        self.limit_selection = None;
        self.limit_selection_anchor = None;
        if self.scale_lock {
            self.apply_scale_to_all(self.stretch_limits, mode);
        } else {
            self.stretch_mode = mode;
            self.rebuild_tile_image();
        }
        cx.notify();
    }

    fn apply_limit_text(&mut self) {
        let (Ok(low), Ok(high)) = (
            self.low_limit_text.parse::<f64>(),
            self.high_limit_text.parse::<f64>(),
        ) else {
            return;
        };
        if low.is_finite() && high.is_finite() && low != high {
            if self.scale_lock {
                self.apply_scale_to_all((low, high), self.stretch_mode);
            } else {
                self.stretch_limits = (low, high);
                self.rebuild_tile_image();
            }
        }
    }

    fn handle_limit_key(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(field) = self.active_limit else {
            return;
        };
        let key = event.keystroke.key.to_ascii_lowercase();
        let mut text = match field {
            LimitField::Low => self.low_limit_text.clone(),
            LimitField::High => self.high_limit_text.clone(),
        };
        let mut cursor = self.limit_cursor.min(text.len());
        let mut selection = self.limit_selection.clone();
        let mut anchor = self.limit_selection_anchor;

        let command = event.keystroke.modifiers.control || event.keystroke.modifiers.platform;
        if command && key == "c" {
            if let Some(range) = selection {
                cx.write_to_clipboard(ClipboardItem::new_string(text[range].to_string()));
            }
            return;
        } else if command && key == "x" {
            if let Some(range) = selection.take() {
                cx.write_to_clipboard(ClipboardItem::new_string(text[range.clone()].to_string()));
                text.replace_range(range.clone(), "");
                cursor = range.start;
                anchor = None;
            }
        } else if command && key == "v" {
            if let Some(value) = cx.read_from_clipboard().and_then(|item| item.text()) {
                let value = numeric_text(&value);
                if let Some(range) = selection.take() {
                    text.replace_range(range.clone(), &value);
                    cursor = range.start + value.len();
                } else {
                    text.insert_str(cursor, &value);
                    cursor += value.len();
                }
                anchor = None;
            } else {
                return;
            }
        } else if command && key == "a" {
            cursor = text.len();
            anchor = Some(0);
            selection = (!text.is_empty()).then_some(0..text.len());
        } else if key == "left" || key == "right" || key == "home" || key == "end" {
            let next_cursor = match key.as_str() {
                "home" => 0,
                "end" => text.len(),
                "left" if !event.keystroke.modifiers.shift && selection.is_some() => {
                    selection.as_ref().unwrap().start
                }
                "right" if !event.keystroke.modifiers.shift && selection.is_some() => {
                    selection.as_ref().unwrap().end
                }
                "left" => cursor.saturating_sub(1),
                _ => (cursor + 1).min(text.len()),
            };
            if event.keystroke.modifiers.shift {
                let selection_anchor = *anchor.get_or_insert(cursor);
                cursor = next_cursor;
                selection = (selection_anchor != cursor)
                    .then_some(selection_anchor.min(cursor)..selection_anchor.max(cursor));
            } else {
                cursor = next_cursor;
                selection = None;
                anchor = None;
            }
        } else if key == "backspace" || key == "delete" {
            delete_limit_character(
                &mut text,
                &mut cursor,
                &mut selection,
                &mut anchor,
                key == "backspace",
            );
        } else {
            return;
        }

        match field {
            LimitField::Low => self.low_limit_text = text,
            LimitField::High => self.high_limit_text = text,
        }
        self.limit_cursor = cursor;
        self.limit_selection = selection;
        self.limit_selection_anchor = anchor;
        self.apply_limit_text();
        cx.notify();
    }

    fn focus_limit(
        &mut self,
        field: LimitField,
        position: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.active_limit = Some(field);
        self.limit_cursor = self.limit_index_for_point(field, position);
        self.limit_selection = None;
        self.limit_selection_anchor = Some(self.limit_cursor);
        self.selecting_limit = true;
        let handle = self.limit_focus_handle(field);
        window.focus(&handle);
        cx.notify();
    }

    fn select_limit_to(&mut self, field: LimitField, position: Point<Pixels>) {
        let anchor = self.limit_selection_anchor.unwrap_or(self.limit_cursor);
        self.active_limit = Some(field);
        self.limit_cursor = self.limit_index_for_point(field, position);
        self.limit_selection = (anchor != self.limit_cursor)
            .then_some(anchor.min(self.limit_cursor)..anchor.max(self.limit_cursor));
    }

    fn limit_focus_handle(&self, field: LimitField) -> FocusHandle {
        match field {
            LimitField::Low => self.low_focus_handle.clone(),
            LimitField::High => self.high_focus_handle.clone(),
        }
    }

    fn limit_text(&self, field: LimitField) -> &str {
        match field {
            LimitField::Low => &self.low_limit_text,
            LimitField::High => &self.high_limit_text,
        }
    }

    fn set_limit_text(&mut self, field: LimitField, text: String) {
        match field {
            LimitField::Low => self.low_limit_text = text,
            LimitField::High => self.high_limit_text = text,
        }
        self.apply_limit_text();
    }

    fn limit_index_for_point(&self, field: LimitField, position: Point<Pixels>) -> usize {
        let (layout, bounds) = match field {
            LimitField::Low => (self.low_last_layout.as_ref(), self.low_last_bounds.as_ref()),
            LimitField::High => (
                self.high_last_layout.as_ref(),
                self.high_last_bounds.as_ref(),
            ),
        };
        match (layout, bounds) {
            (Some(layout), Some(bounds)) => layout
                .closest_index_for_x(position.x - bounds.left())
                .min(self.limit_text(field).len()),
            _ => self.limit_text(field).len(),
        }
    }

    fn refresh_cursor_readout(&mut self) {
        self.cursor_readout = None;
        if self.view_mode == ViewMode::MultiImage {
            let Some(cursor) = self.cursor_view else {
                return;
            };
            let Some((frame_id, x, y)) = self.multi_image_pixel_at(cursor) else {
                return;
            };
            let Some(frame) = self.frames.iter().find(|frame| frame.id == frame_id) else {
                return;
            };
            let Some(wcs) = frame.source.as_ref().and_then(|source| source.wcs.as_ref()) else {
                return;
            };
            let value = match (frame.tile_region, frame.tile_stride, &frame.tile_values) {
                (Some(region), Some((stride_x, stride_y)), Some(values))
                    if x >= region.x
                        && x < region.x + region.width
                        && y >= region.y
                        && y < region.y + region.height =>
                {
                    let sample_x = (x - region.x) / stride_x;
                    let sample_y = (y - region.y) / stride_y;
                    values
                        .get(sample_y * ((region.width - 1) / stride_x + 1) + sample_x)
                        .copied()
                }
                _ => None,
            };
            self.cursor_readout = Some(CursorReadout {
                pixel: (x + 1, y + 1),
                world: wcs.pixel_to_world((x + 1) as f64, (y + 1) as f64),
                value,
            });
            return;
        }
        let (Some((width, height)), Some(cursor), Some(source)) =
            (self.image_info, self.cursor_view, self.source.as_ref())
        else {
            return;
        };
        let scale = self.fit_scale * self.zoom;
        let x_from_left = width as f32 / 2.0 + (cursor.0 - self.pan.0) / scale;
        let y_from_top = height as f32 / 2.0 + (cursor.1 - self.pan.1) / scale;
        if !(0.0..width as f32).contains(&x_from_left)
            || !(0.0..height as f32).contains(&y_from_top)
        {
            return;
        }

        let x = x_from_left.floor() as usize;
        let y = height - 1 - y_from_top.floor() as usize;
        let value = match (self.tile_region, self.tile_stride, &self.tile_values) {
            (Some(region), Some((stride_x, stride_y)), Some(values))
                if x >= region.x
                    && x < region.x + region.width
                    && y >= region.y
                    && y < region.y + region.height =>
            {
                let sample_x = (x - region.x) / stride_x;
                let sample_y = (y - region.y) / stride_y;
                values
                    .get(sample_y * ((region.width - 1) / stride_x + 1) + sample_x)
                    .copied()
            }
            _ => None,
        };
        let pixel = (x + 1, y + 1);
        self.cursor_readout = Some(CursorReadout {
            pixel,
            world: source
                .wcs
                .as_ref()
                .and_then(|wcs| wcs.pixel_to_world(pixel.0 as f64, pixel.1 as f64)),
            value,
        });
    }

    fn region_for_viewport(&self, viewport: (f32, f32), margin: f32) -> Option<ImageRegion> {
        let (width, height) = self.image_info?;
        let scale = self.fit_scale * self.zoom;
        let center_x = width as f32 / 2.0 - self.pan.0 / scale;
        let center_y = visible_y_center(height, self.pan.1, scale);
        let half_width = viewport.0 / (2.0 * scale) * margin;
        let half_height = viewport.1 / (2.0 * scale) * margin;
        Some(clamp_region(
            center_x - half_width,
            center_y - half_height,
            center_x + half_width,
            center_y + half_height,
            width,
            height,
        ))
    }

    fn refresh_histogram(&mut self) {
        let (Some(visible), Some(tile), Some(stride), Some(sample_size), Some(values)) = (
            self.region_for_viewport(self.viewport_size, 1.0),
            self.tile_region,
            self.tile_stride,
            self.tile_sample_size,
            self.tile_values.as_deref(),
        ) else {
            self.histogram.fill(0);
            self.histogram_range = (0.0, 1.0);
            return;
        };
        (self.histogram, self.histogram_range) =
            histogram_region_bins(values, sample_size, tile, stride, visible, HISTOGRAM_BINS);
    }

    fn request_region_for(
        &mut self,
        frame_id: u64,
        region: ImageRegion,
        display_scale: f32,
        cx: &mut Context<Self>,
    ) {
        let Some(frame_index) = self.frames.iter().position(|frame| frame.id == frame_id) else {
            return;
        };
        if !self.frames[frame_index].needs_region(region, display_scale) {
            self.frames[frame_index].pending_region = None;
            return;
        }

        let request = (region, display_scale);
        if let Some(loading) = self.frames[frame_index].loading_region {
            self.frames[frame_index].pending_region = (request != loading).then_some(request);
            return;
        }

        let Some(source) = self.frames[frame_index].source.clone() else {
            return;
        };
        let generation = self.frames[frame_index].generation;
        self.frames[frame_index].loading_region = Some(request);
        cx.spawn(async move |viewer, cx| {
            let mut next = Some(request);
            while let Some((region, display_scale)) = next {
                let source_for_worker = source.clone();
                let result = cx
                    .background_executor()
                    .spawn(async move { source_for_worker.read_region(region, display_scale) })
                    .await;
                next = viewer
                    .update(cx, |this, cx| {
                        let Some(frame_index) =
                            this.frames.iter().position(|frame| frame.id == frame_id)
                        else {
                            return None;
                        };
                        let active = frame_index == this.active_frame_index;
                        let next = {
                            let frame = &mut this.frames[frame_index];
                            if frame.generation != generation {
                                return None;
                            }

                            frame.loading_region = None;
                            let succeeded = result.is_ok();
                            if let Ok(tile) = result {
                                frame.install_tile(tile);
                            }
                            let pending = if succeeded {
                                frame.pending_region.take()
                            } else {
                                frame.pending_region = None;
                                None
                            };
                            if let Some(pending) = pending
                                .filter(|(region, scale)| frame.needs_region(*region, *scale))
                            {
                                frame.loading_region = Some(pending);
                                Some(pending)
                            } else {
                                None
                            }
                        };
                        if active {
                            this.refresh_cursor_readout();
                        }
                        if (active || this.view_mode == ViewMode::MultiImage)
                            && !this.histogram_pending
                        {
                            this.refresh_view_histogram();
                        }
                        cx.notify();
                        next
                    })
                    .ok()
                    .flatten();
            }
        })
        .detach();
    }
}

impl EntityInputHandler for FitsViewer {
    fn text_for_range(
        &mut self,
        range: Range<usize>,
        actual_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let text = self.limit_text(self.active_limit?).to_string();
        let start = range.start.min(text.len());
        let end = range.end.min(text.len()).max(start);
        actual_range.replace(start..end);
        Some(text[start..end].to_string())
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        self.active_limit?;
        Some(UTF16Selection {
            range: self
                .limit_selection
                .clone()
                .unwrap_or(self.limit_cursor..self.limit_cursor),
            reversed: self
                .limit_selection_anchor
                .is_some_and(|anchor| anchor > self.limit_cursor),
        })
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        None
    }

    fn unmark_text(&mut self, _window: &mut Window, _cx: &mut Context<Self>) {}

    fn replace_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        new_text: &str,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(field) = self.active_limit else {
            return;
        };
        let mut text = self.limit_text(field).to_string();
        let range = range
            .or_else(|| self.limit_selection.clone())
            .unwrap_or(self.limit_cursor..self.limit_cursor);
        let start = range.start.min(text.len());
        let end = range.end.min(text.len()).max(start);
        let inserted = numeric_text(new_text);
        text.replace_range(start..end, &inserted);
        self.limit_cursor = start + inserted.len();
        self.limit_selection = None;
        self.limit_selection_anchor = None;
        self.set_limit_text(field, text);
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range: Option<Range<usize>>,
        new_text: &str,
        _new_selected_range: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.replace_text_in_range(range, new_text, window, cx);
    }

    fn bounds_for_range(
        &mut self,
        range: Range<usize>,
        _element_bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let (layout, bounds) = match self.active_limit? {
            LimitField::Low => (self.low_last_layout.as_ref()?, self.low_last_bounds?),
            LimitField::High => (self.high_last_layout.as_ref()?, self.high_last_bounds?),
        };
        let start = range.start.min(self.limit_text(self.active_limit?).len());
        let end = range
            .end
            .min(self.limit_text(self.active_limit?).len())
            .max(start);
        Some(Bounds::from_corners(
            point(bounds.left() + layout.x_for_index(start), bounds.top()),
            point(bounds.left() + layout.x_for_index(end), bounds.bottom()),
        ))
    }

    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        let field = self.active_limit?;
        let (layout, bounds) = match field {
            LimitField::Low => (self.low_last_layout.as_ref()?, self.low_last_bounds?),
            LimitField::High => (self.high_last_layout.as_ref()?, self.high_last_bounds?),
        };
        Some(
            layout
                .closest_index_for_x(point.x - bounds.left())
                .min(self.limit_text(field).len()),
        )
    }
}

struct LimitTextElement {
    viewer: Entity<FitsViewer>,
    field: LimitField,
    focus_handle: FocusHandle,
}

struct LimitTextPrepaint {
    line: Option<ShapedLine>,
    cursor: Option<PaintQuad>,
    selection: Option<PaintQuad>,
}

impl IntoElement for LimitTextElement {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

impl Element for LimitTextElement {
    type RequestLayoutState = ();
    type PrepaintState = LimitTextPrepaint;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.size.width = relative(1.0).into();
        style.size.height = window.line_height().into();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let (text, cursor, selection, focused) = {
            let viewer = self.viewer.read(cx);
            let text: SharedString = viewer.limit_text(self.field).to_string().into();
            let focused =
                self.focus_handle.is_focused(window) && viewer.active_limit == Some(self.field);
            (
                text,
                viewer.limit_cursor.min(viewer.limit_text(self.field).len()),
                viewer.limit_selection.clone(),
                focused,
            )
        };
        let style = window.text_style();
        let run = TextRun {
            len: text.len(),
            font: style.font(),
            color: style.color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let line = window.text_system().shape_line(
            text,
            style.font_size.to_pixels(window.rem_size()),
            &[run],
            None,
        );
        let selection = if focused {
            selection.filter(|range| !range.is_empty()).map(|range| {
                fill(
                    Bounds::from_corners(
                        point(bounds.left() + line.x_for_index(range.start), bounds.top()),
                        point(bounds.left() + line.x_for_index(range.end), bounds.bottom()),
                    ),
                    rgba(0x3311ff30),
                )
            })
        } else {
            None
        };
        let cursor = (focused && selection.is_none()).then(|| {
            fill(
                Bounds::new(
                    point(bounds.left() + line.x_for_index(cursor), bounds.top()),
                    size(px(1.0), bounds.bottom() - bounds.top()),
                ),
                rgb(0xb0cfff),
            )
        });
        LimitTextPrepaint {
            line: Some(line),
            cursor,
            selection,
        }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        window.handle_input(
            &self.focus_handle,
            ElementInputHandler::new(bounds, self.viewer.clone()),
            cx,
        );
        if let Some(selection) = prepaint.selection.take() {
            window.paint_quad(selection);
        }
        let line = prepaint.line.take().unwrap();
        line.paint(bounds.origin, window.line_height(), window, cx)
            .unwrap();
        if let Some(cursor) = prepaint.cursor.take() {
            window.paint_quad(cursor);
        }
        self.viewer.update(cx, |viewer, _| match self.field {
            LimitField::Low => {
                viewer.low_last_layout = Some(line);
                viewer.low_last_bounds = Some(bounds);
            }
            LimitField::High => {
                viewer.high_last_layout = Some(line);
                viewer.high_last_bounds = Some(bounds);
            }
        });
    }
}

impl Render for FitsViewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bounds = window.bounds();
        let total_width = (f32::from(bounds.size.width) - 300.0).max(1.0);
        let columns = if self.view_mode == ViewMode::Columns {
            self.frames.len()
        } else {
            1
        };
        let rows = if self.view_mode == ViewMode::Rows {
            self.frames.len()
        } else {
            1
        };
        let viewport = (
            total_width / columns as f32,
            (f32::from(bounds.size.height) - 44.0).max(1.0) / rows as f32,
        );
        if self.viewport_size != viewport {
            for frame in &mut self.frames {
                if frame.fit_basis.0 > 0 && frame.fit_basis.1 > 0 {
                    let fit_scale = (viewport.0 / frame.fit_basis.0 as f32)
                        .min(viewport.1 / frame.fit_basis.1 as f32)
                        .min(1.0);
                    let ratio = fit_scale / frame.fit_scale;
                    frame.fit_scale = fit_scale;
                    frame.pan.0 *= ratio;
                    frame.pan.1 *= ratio;
                }
            }
            self.viewport_size = viewport;
            if !self.histogram_pending {
                self.refresh_view_histogram();
            }
            if self.wcs_lock {
                let frame_id = self.id;
                self.sync_wcs_lock_from(frame_id, cx);
            } else if self.view_mode == ViewMode::MultiImage {
                if let Some(frame) = self.multi_image_reference(None) {
                    self.sync_wcs_lock_from(frame.id, cx);
                }
            }
        }
        div()
            .id("viewer-root")
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0x1a1a2e))
            .child(self.render_toolbar(cx))
            .child(
                div()
                    .flex_1()
                    .flex()
                    .overflow_hidden()
                    .child(self.render_left_panel(cx))
                    .child(self.render_canvas(window, cx)),
            )
    }
}

impl FitsViewer {
    fn render_left_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("left-panel")
            .w(px(300.0))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(0x16213e))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .child(self.render_tab_button("Viewport", PanelTab::Viewport, cx))
                    .child(self.render_tab_button("Header", PanelTab::Header, cx)),
            )
            .child(match self.panel_tab {
                PanelTab::Viewport => self.render_viewport_panel(cx).into_any_element(),
                PanelTab::Header => self.render_header_panel().into_any_element(),
            })
    }

    fn render_tab_button(
        &self,
        label: &'static str,
        tab: PanelTab,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = self.panel_tab == tab;
        div()
            .id(match tab {
                PanelTab::Viewport => "viewport-tab",
                PanelTab::Header => "header-tab",
            })
            .flex_1()
            .py_2()
            .text_sm()
            .text_center()
            .text_color(rgb(if selected { 0xe0e0e0 } else { 0x888888 }))
            .bg(rgb(if selected { 0x243b63 } else { 0x16213e }))
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _window, cx| {
                this.panel_tab = tab;
                this.active_limit = None;
                this.limit_selection = None;
                this.limit_selection_anchor = None;
                cx.notify();
            }))
            .child(label)
    }

    fn render_header_panel(&self) -> impl IntoElement {
        let rows = if self.header.is_empty() {
            vec!["No FITS header loaded".to_string()]
        } else {
            self.header.clone()
        };

        div()
            .id("header-panel")
            .flex_1()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .text_color(rgb(0xe0e0e0))
            .overflow_y_scroll()
            .children(
                rows.into_iter()
                    .map(|row| div().text_xs().font_family("monospace").child(row)),
            )
    }

    fn render_viewport_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let max_count = self.histogram.iter().copied().max().unwrap_or(0).max(1);
        let histogram_height = 96.0;
        let log_max = (max_count as f64 + 1.0).ln();
        let bins = self.histogram.iter().map(|&count| {
            let height = if count == 0 {
                0.0
            } else {
                histogram_height * ((count as f64 + 1.0).ln() / log_max) as f32
            };
            div().flex_1().h(px(height)).bg(rgb(0x88aadd))
        });
        let limits_valid = self.limit_texts_valid();
        div()
            .id("viewport-panel")
            .flex_1()
            .flex()
            .flex_col()
            .gap_3()
            .p_3()
            .text_color(rgb(0xe0e0e0))
            .overflow_y_scroll()
            .child(self.render_frame_controls(cx))
            .capture_any_mouse_down(cx.listener(|this, _event, _window, cx| {
                if this.active_limit.is_some() {
                    this.active_limit = None;
                    this.selecting_limit = false;
                    this.limit_selection = None;
                    this.limit_selection_anchor = None;
                    cx.notify();
                }
            }))
            .child(div().text_sm().child("Displayed region histogram (log)"))
            .child(
                div()
                    .h(px(histogram_height))
                    .flex()
                    .flex_row()
                    .items_end()
                    .gap(px(1.0))
                    .bg(rgb(0x101827))
                    .children(bins),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .text_xs()
                    .text_color(rgb(0xaaaaaa))
                    .child(format!("{:.4e}", self.histogram_range.0))
                    .child(format!("{:.4e}", self.histogram_range.1)),
            )
            .child(self.render_limit_field("Low", LimitField::Low, limits_valid, cx))
            .child(self.render_limit_field("High", LimitField::High, limits_valid, cx))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_2()
                    .child(self.render_limit_preset_button(
                        if self.min_max_scanning {
                            "Scanning…"
                        } else {
                            "Min/Max"
                        },
                        "min-max-cut",
                        LimitPreset::MinMax,
                        cx,
                    ))
                    .child(self.render_limit_preset_button(
                        "Local Cut",
                        "local-cut",
                        LimitPreset::LocalCut,
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_2()
                    .child(self.render_stretch_button("Log", StretchMode::Log, cx))
                    .child(self.render_stretch_button("Asinh", StretchMode::Asinh, cx))
                    .child(self.render_color_map_button(cx)),
            )
    }

    fn render_frame_controls(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(div().text_xs().text_color(rgb(0xaaaaaa)).child(format!(
                "Frame {} of {}",
                self.active_frame_index + 1,
                self.frames.len()
            )))
            .child(self.render_open_button(cx))
            .child(self.render_frame_button("New Frame", "new-frame", FrameAction::New, cx))
            .child(self.render_frame_button(
                "Extract to new frame",
                "extract-frame",
                FrameAction::Extract,
                cx,
            ))
            .child(self.render_frame_button(
                "Save frame to file",
                "save-frame",
                FrameAction::Save,
                cx,
            ))
            .child(self.render_frame_button(
                "Delete Frame",
                "delete-frame",
                FrameAction::Delete,
                cx,
            ))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_2()
                    .child(self.render_frame_button(
                        "Previous",
                        "previous-frame",
                        FrameAction::Previous,
                        cx,
                    ))
                    .child(self.render_frame_button("Next", "next-frame", FrameAction::Next, cx)),
            )
            .child(div().text_xs().text_color(rgb(0xaaaaaa)).child("Tiling"))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap_2()
                    .child(self.render_frame_button(
                        "Single frame",
                        "single-view",
                        FrameAction::SingleView,
                        cx,
                    ))
                    .child(self.render_frame_button(
                        if self.view_mode == ViewMode::Rows {
                            "Tile: Row"
                        } else {
                            "Tile: Column"
                        },
                        "tile-view",
                        FrameAction::TileView,
                        cx,
                    )),
            )
            .child(self.render_frame_button(
                "Single-frame multi-image",
                "multi-image-view",
                FrameAction::MultiImage,
                cx,
            ))
            .when_some(self.view_error.as_ref(), |el, error| {
                el.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0xff6b6b))
                        .child(error.clone()),
                )
            })
            .child(self.render_lock_controls(cx))
    }

    fn render_frame_button(
        &self,
        label: &'static str,
        id: &'static str,
        action: FrameAction,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = match action {
            FrameAction::TileView => matches!(self.view_mode, ViewMode::Columns | ViewMode::Rows),
            FrameAction::SingleView => self.view_mode == ViewMode::Single,
            FrameAction::MultiImage => self.view_mode == ViewMode::MultiImage,
            _ => false,
        };
        div()
            .id(id)
            .flex_1()
            .px_2()
            .py_1()
            .rounded_sm()
            .bg(rgb(if selected { 0x0f3460 } else { 0x263244 }))
            .text_sm()
            .text_center()
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| match action {
                FrameAction::New => this.new_frame(cx),
                FrameAction::Extract => this.extract_active_region(cx),
                FrameAction::Save => this.save_active_frame(cx),
                FrameAction::Delete => this.delete_active_frame(cx),
                FrameAction::Previous => {
                    let previous =
                        (this.active_frame_index + this.frames.len() - 1) % this.frames.len();
                    this.switch_frame(previous, cx);
                }
                FrameAction::Next => {
                    let next = (this.active_frame_index + 1) % this.frames.len();
                    this.switch_frame(next, cx);
                }
                FrameAction::TileView => {
                    this.view_mode = match this.view_mode {
                        ViewMode::Columns => ViewMode::Rows,
                        ViewMode::Rows => ViewMode::Columns,
                        _ => ViewMode::Columns,
                    };
                    cx.notify();
                }
                FrameAction::SingleView => {
                    this.view_mode = ViewMode::Single;
                    this.view_error = None;
                    cx.notify();
                }
                FrameAction::MultiImage => this.show_multi_image(cx),
            }))
            .child(label)
    }

    fn render_lock_controls(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(div().text_sm().child("Locks"))
            .child(self.render_lock_checkbox(
                "Lock WCS",
                "lock-wcs-checkbox",
                self.wcs_lock,
                LockKind::Wcs,
                cx,
            ))
            .child(self.render_lock_checkbox(
                "Lock scale",
                "lock-scale-checkbox",
                self.scale_lock,
                LockKind::Scale,
                cx,
            ))
    }

    fn render_lock_checkbox(
        &self,
        label: &'static str,
        id: &'static str,
        checked: bool,
        kind: LockKind,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .flex()
            .flex_row()
            .items_center()
            .gap_2()
            .cursor_pointer()
            .child(
                div()
                    .w(px(16.0))
                    .h(px(16.0))
                    .border_1()
                    .border_color(rgb(if checked { 0x88aadd } else { 0x667080 }))
                    .bg(rgb(if checked { 0x0f3460 } else { 0x101827 }))
                    .text_xs()
                    .text_center()
                    .child(if checked { "✓" } else { "" }),
            )
            .child(div().text_sm().child(label))
            .on_click(cx.listener(move |this, _, _, cx| match kind {
                LockKind::Wcs => this.toggle_wcs_lock(cx),
                LockKind::Scale => this.toggle_scale_lock(cx),
            }))
    }

    fn render_open_button(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("open-button")
            .w_full()
            .px_3()
            .py_2()
            .rounded_md()
            .bg(rgb(0x0f3460))
            .text_color(rgb(0xe0e0e0))
            .cursor_pointer()
            .on_click(cx.listener(Self::open_active_frame))
            .child("Open FITS File")
    }

    fn render_limit_field(
        &self,
        label: &'static str,
        field: LimitField,
        limits_valid: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = self.active_limit == Some(field);
        let focus_handle = match field {
            LimitField::Low => self.low_focus_handle.clone(),
            LimitField::High => self.high_focus_handle.clone(),
        };
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap_2()
            .child(div().w(px(40.0)).text_sm().child(label))
            .child(
                div()
                    .id(match field {
                        LimitField::Low => "low-limit-field",
                        LimitField::High => "high-limit-field",
                    })
                    .flex_1()
                    .h(px(28.0))
                    .px_2()
                    .bg(rgb(0x101827))
                    .border_1()
                    .border_color(rgb(if !limits_valid {
                        0xff6b6b
                    } else if selected {
                        0x88aadd
                    } else {
                        0x3a4659
                    }))
                    .text_sm()
                    .cursor_text()
                    .track_focus(&focus_handle)
                    .child(LimitTextElement {
                        viewer: cx.entity(),
                        field,
                        focus_handle,
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            this.focus_limit(field, event.position, window, cx);
                        }),
                    )
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _event: &MouseUpEvent, _window, _cx| {
                            this.selecting_limit = false;
                        }),
                    )
                    .on_mouse_up_out(
                        MouseButton::Left,
                        cx.listener(|this, _event: &MouseUpEvent, _window, _cx| {
                            this.selecting_limit = false;
                        }),
                    )
                    .on_mouse_move(
                        cx.listener(move |this, event: &MouseMoveEvent, _window, cx| {
                            if this.selecting_limit {
                                this.select_limit_to(field, event.position);
                                cx.notify();
                            }
                        }),
                    )
                    .on_key_down(cx.listener(Self::handle_limit_key)),
            )
    }

    fn render_stretch_button(
        &self,
        label: &'static str,
        mode: StretchMode,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let selected = self.stretch_mode == mode;
        div()
            .id(match mode {
                StretchMode::Log => "log-stretch",
                StretchMode::Asinh => "asinh-stretch",
                StretchMode::Linear => unreachable!(),
            })
            .flex_1()
            .px_2()
            .py_1()
            .rounded_sm()
            .bg(rgb(if selected { 0x0f3460 } else { 0x263244 }))
            .text_sm()
            .text_center()
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _window, cx| {
                this.set_stretch_mode(
                    if this.stretch_mode == mode {
                        StretchMode::Linear
                    } else {
                        mode
                    },
                    cx,
                );
            }))
            .child(label)
    }

    fn render_color_map_button(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let selected = self.color_map == ColorMap::Ds9A;
        div()
            .id("ds9-a-colormap")
            .flex_1()
            .px_2()
            .py_1()
            .rounded_sm()
            .bg(rgb(if selected { 0x0f3460 } else { 0x263244 }))
            .text_sm()
            .text_center()
            .cursor_pointer()
            .on_click(cx.listener(|this, _, _window, cx| {
                this.color_map = if this.color_map == ColorMap::Ds9A {
                    ColorMap::Gray
                } else {
                    ColorMap::Ds9A
                };
                this.rebuild_tile_image();
                cx.notify();
            }))
            .child("A")
    }

    fn render_limit_preset_button(
        &self,
        label: &'static str,
        id: &'static str,
        preset: LimitPreset,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .flex_1()
            .px_2()
            .py_1()
            .rounded_sm()
            .bg(rgb(0x263244))
            .text_sm()
            .text_center()
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| this.apply_limit_preset(preset, cx)))
            .child(label)
    }

    fn open_active_frame(
        &mut self,
        _event: &ClickEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let frame_id = self.id;
        self.active_limit = None;
        self.selecting_limit = false;
        self.limit_selection = None;
        self.limit_selection_anchor = None;
        let picker_generation = self.file_generation;
        let bounds = window.bounds();
        let full_width = (f32::from(bounds.size.width) - 300.0).max(1.0);
        let viewport = (
            if self.view_mode == ViewMode::Columns {
                full_width / self.frames.len() as f32
            } else {
                full_width
            },
            (f32::from(bounds.size.height) - 44.0).max(1.0)
                / if self.view_mode == ViewMode::Rows {
                    self.frames.len() as f32
                } else {
                    1.0
                },
        );
        let picker = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open FITS image".into()),
        });
        cx.spawn(async move |entity, cx| {
            let paths = match picker.await {
                Ok(Ok(Some(paths))) => paths,
                Ok(Ok(None)) | Err(_) => return,
                Ok(Err(error)) => {
                    let _ = entity.update(cx, |this, cx| {
                        if let Some(frame) =
                            this.frames.iter_mut().find(|frame| frame.id == frame_id)
                        {
                            if frame.file_generation == picker_generation {
                                frame.error_msg = Some(format!("File picker failed: {error}"));
                                cx.notify();
                            }
                        }
                    });
                    return;
                }
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };

            let file_generation = match entity.update(cx, |this, _| {
                let Some(frame) = this.frames.iter_mut().find(|frame| frame.id == frame_id) else {
                    return None;
                };
                if frame.file_generation != picker_generation {
                    return None;
                }
                frame.file_generation = frame.file_generation.wrapping_add(1);
                frame.generation = frame.generation.wrapping_add(1);
                frame.source = None;
                frame.loading_region = None;
                frame.pending_region = None;
                frame.histogram_generation = frame.histogram_generation.wrapping_add(1);
                frame.histogram_pending = false;
                frame.loading_file = true;
                frame.min_max_scanning = false;
                frame.error_msg = None;
                Some(frame.file_generation)
            }) {
                Ok(Some(file_generation)) => file_generation,
                Err(_) | Ok(None) => return,
            };
            let task = cx.background_executor().spawn(async move {
                let source = Arc::new(FitsSource::open(path)?);
                let region = source.initial_region();
                let fit_scale = (viewport.0 / region.width as f32)
                    .min(viewport.1 / region.height as f32)
                    .min(1.0);
                let tile = source.read_region(region, fit_scale)?;
                anyhow::Ok((source, tile, fit_scale, region))
            });
            let result = task.await;
            let _ = entity.update(cx, |this, cx| {
                let Some(frame_index) = this.frames.iter().position(|frame| frame.id == frame_id)
                else {
                    return;
                };
                let active = this.frames[this.active_frame_index].id == frame_id;
                let multi_image_anchor = (this.view_mode == ViewMode::MultiImage)
                    .then(|| this.multi_image_reference(Some(frame_id)).map(|frame| frame.id))
                    .flatten();
                let locked_scale = if this.scale_lock {
                    this.frames
                        .iter()
                        .find(|frame| frame.id != frame_id && frame.image_info.is_some())
                        .map(|frame| (frame.stretch_limits, frame.stretch_mode))
                        .or_else(|| {
                            let frame = &this.frames[frame_index];
                            frame
                                .image_info
                                .map(|_| (frame.stretch_limits, frame.stretch_mode))
                        })
                } else {
                    None
                };
                let propagate_scale = this.scale_lock && locked_scale.is_none();
                let mut scale_to_propagate = None;
                let frame = &mut this.frames[frame_index];
                if frame.file_generation != file_generation {
                    return;
                }
                match result {
                    Ok((source, tile, fit_scale, region)) => {
                        let (mut limits, mode) = locked_scale.unwrap_or_else(|| {
                            let mut limits = source.stretch;
                            if limits.1 <= limits.0 {
                                limits.1 = limits.0 + limits.0.abs().max(1.0) * 1e-10;
                            }
                            (limits, StretchMode::Linear)
                        });
                        if limits.1 == limits.0 {
                            limits.1 = limits.0 + limits.0.abs().max(1.0) * 1e-10;
                        }
                        frame.fit_scale = fit_scale;
                        frame.fit_basis = (region.width, region.height);
                        frame.image_info = Some((source.width, source.height));
                        frame.header = source.header.clone();
                        frame.stretch_limits = limits;
                        frame.min_max_scanning = false;
                        frame.low_limit_text = format_limit(limits.0);
                        frame.high_limit_text = format_limit(limits.1);
                        frame.stretch_mode = mode;
                        if propagate_scale {
                            scale_to_propagate = Some((limits, mode));
                        }
                        frame.source = Some(source);
                        frame.install_tile(tile);
                        frame.zoom = 1.0;
                        frame.pan = (0.0, 0.0);
                        frame.loading_region = None;
                        frame.pending_region = None;
                        frame.loading_file = false;
                        frame.error_msg = None;
                    }
                    Err(error) => {
                        frame.source = None;
                        frame.render_image = None;
                        frame.image_info = None;
                        frame.tile_region = None;
                        frame.tile_stride = None;
                        frame.tile_sample_size = None;
                        frame.tile_values = None;
                        frame.histogram.fill(0);
                        frame.histogram_range = (0.0, 1.0);
                        frame.header.clear();
                        frame.loading_file = false;
                        frame.error_msg = Some(format!("Failed to load: {error}"));
                    }
                }
                if let Some((limits, mode)) = scale_to_propagate {
                    this.apply_scale_to_all(limits, mode);
                }
                if let Some(anchor_id) = multi_image_anchor {
                    this.sync_wcs_lock_from(anchor_id, cx);
                } else if active && this.wcs_lock {
                    this.sync_wcs_lock_from(frame_id, cx);
                }
                if active {
                    this.active_limit = None;
                    this.limit_selection = None;
                    this.limit_selection_anchor = None;
                    this.refresh_cursor_readout();
                    this.refresh_view_histogram();
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn limit_texts_valid(&self) -> bool {
        matches!(
            (self.low_limit_text.parse::<f64>(), self.high_limit_text.parse::<f64>()),
            (Ok(low), Ok(high)) if low.is_finite() && high.is_finite() && low != high
        )
    }

    fn render_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let frame_text = format!(
            "Frame {} of {}",
            self.active_frame_index + 1,
            self.frames.len()
        );
        let info_text = if self.loading_file {
            "Loading FITS image...".to_string()
        } else {
            match self.image_info {
                Some((w, h)) => format!("{w}×{h} px"),
                None => "No file loaded".to_string(),
            }
        };
        let cursor_text = self.cursor_readout.as_ref().map_or_else(
            || "Pixel — | WCS — | Value —".to_string(),
            |readout| {
                let world = readout
                    .world
                    .map_or_else(|| "—".to_string(), |(x, y)| format!("{x:.6}°, {y:.6}°"));
                let unit = self
                    .source
                    .as_ref()
                    .and_then(|source| source.unit.as_deref())
                    .unwrap_or("");
                let value = readout.value.map_or_else(
                    || "—".to_string(),
                    |value| {
                        if unit.is_empty() {
                            format!("{value:.6}")
                        } else {
                            format!("{value:.6} {unit}")
                        }
                    },
                );
                format!(
                    "Pixel {}, {} | WCS {world} | Value {value}",
                    readout.pixel.0, readout.pixel.1
                )
            },
        );
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap_2()
            .px_4()
            .py_2()
            .bg(rgb(0x16213e))
            .child(
                div()
                    .id("legacy-open-button")
                    .hidden()
                    .px_3()
                    .py_1()
                    .rounded_md()
                    .bg(rgb(0x0f3460))
                    .text_color(rgb(0xe0e0e0))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _event, window, cx| {
                        let frame_id = this.id;
                        this.active_limit = None;
                        this.selecting_limit = false;
                        this.limit_selection = None;
                        this.limit_selection_anchor = None;
                        let picker_generation = this.file_generation;
                        let bounds = window.bounds();
                        let viewport = (
                            (f32::from(bounds.size.width) - 300.0).max(1.0),
                            (f32::from(bounds.size.height) - 44.0).max(1.0),
                        );
                        let picker = cx.prompt_for_paths(PathPromptOptions {
                            files: true,
                            directories: false,
                            multiple: false,
                            prompt: Some("Open FITS image".into()),
                        });
                        cx.spawn(async move |entity, cx| {
                            let paths = match picker.await {
                                Ok(Ok(Some(paths))) => paths,
                                Ok(Ok(None)) | Err(_) => return,
                                Ok(Err(error)) => {
                                    let _ = entity.update(cx, |this, cx| {
                                        if let Some(frame) = this
                                            .frames
                                            .iter_mut()
                                            .find(|frame| frame.id == frame_id)
                                        {
                                            if frame.file_generation == picker_generation {
                                                frame.error_msg =
                                                    Some(format!("File picker failed: {error}"));
                                                cx.notify();
                                            }
                                        }
                                    });
                                    return;
                                }
                            };
                            let Some(path) = paths.into_iter().next() else {
                                return;
                            };

                            let file_generation = match entity.update(cx, |this, _| {
                                let Some(frame) =
                                    this.frames.iter_mut().find(|frame| frame.id == frame_id)
                                else {
                                    return None;
                                };
                                if frame.file_generation != picker_generation {
                                    return None;
                                }
                                frame.file_generation = frame.file_generation.wrapping_add(1);
                                frame.generation = frame.generation.wrapping_add(1);
                                frame.source = None;
                                frame.loading_region = None;
                                frame.pending_region = None;
                                frame.histogram_generation =
                                    frame.histogram_generation.wrapping_add(1);
                                frame.histogram_pending = false;
                                frame.loading_file = true;
                                frame.error_msg = None;
                                Some(frame.file_generation)
                            }) {
                                Ok(Some(file_generation)) => file_generation,
                                Err(_) => return,
                                Ok(None) => return,
                            };
                            let task = cx.background_executor().spawn(async move {
                                let source = Arc::new(FitsSource::open(path)?);
                                let region = source.initial_region();
                                let fit_scale = (viewport.0 / region.width as f32)
                                    .min(viewport.1 / region.height as f32)
                                    .min(1.0);
                                let tile = source.read_region(region, fit_scale)?;
                                anyhow::Ok((source, tile, fit_scale))
                            });
                            let result = task.await;
                            let _ = entity.update(cx, |this, cx| {
                                let Some(frame_index) =
                                    this.frames.iter().position(|frame| frame.id == frame_id)
                                else {
                                    return;
                                };
                                let active = this.frames[this.active_frame_index].id == frame_id;
                                let locked_scale = this.scale_lock.then(|| this.scale_reference());
                                let frame = &mut this.frames[frame_index];
                                if frame.file_generation != file_generation {
                                    return;
                                }
                                match result {
                                    Ok((source, tile, fit_scale)) => {
                                        let (mut limits, mode) =
                                            locked_scale.unwrap_or_else(|| {
                                                let mut limits = source.stretch;
                                                if limits.1 <= limits.0 {
                                                    limits.1 =
                                                        limits.0 + limits.0.abs().max(1.0) * 1e-10;
                                                }
                                                (limits, StretchMode::Linear)
                                            });
                                        if limits.1 == limits.0 {
                                            limits.1 = limits.0 + limits.0.abs().max(1.0) * 1e-10;
                                        }
                                        frame.fit_scale = fit_scale;
                                        frame.image_info = Some((source.width, source.height));
                                        frame.header = source.header.clone();
                                        frame.stretch_limits = limits;
                                        frame.low_limit_text = format_limit(limits.0);
                                        frame.high_limit_text = format_limit(limits.1);
                                        frame.stretch_mode = mode;
                                        frame.source = Some(source);
                                        frame.install_tile(tile);
                                        frame.zoom = 1.0;
                                        frame.pan = (0.0, 0.0);
                                        frame.loading_region = None;
                                        frame.pending_region = None;
                                        frame.loading_file = false;
                                        frame.error_msg = None;
                                    }
                                    Err(error) => {
                                        frame.source = None;
                                        frame.render_image = None;
                                        frame.image_info = None;
                                        frame.tile_region = None;
                                        frame.tile_stride = None;
                                        frame.tile_sample_size = None;
                                        frame.tile_values = None;
                                        frame.histogram.fill(0);
                                        frame.histogram_range = (0.0, 1.0);
                                        frame.header.clear();
                                        frame.loading_file = false;
                                        frame.error_msg = Some(format!("Failed to load: {error}"));
                                    }
                                }
                                if active {
                                    this.active_limit = None;
                                    this.limit_selection = None;
                                    this.limit_selection_anchor = None;
                                    if this.wcs_lock {
                                        this.sync_wcs_lock_from(frame_id, cx);
                                    }
                                    this.refresh_cursor_readout();
                                }
                                if (active || this.view_mode == ViewMode::MultiImage)
                                    && !this.histogram_pending
                                {
                                    this.refresh_view_histogram();
                                }
                                cx.notify();
                            });
                        })
                        .detach();
                    }))
                    .child("Open FITS File"),
            )
            .child(div().text_color(rgb(0xaaaaaa)).child(frame_text))
            .child(div().text_color(rgb(0x888888)).child(info_text))
            .child(div().text_sm().text_color(rgb(0xb0b0b0)).child(cursor_text))
    }

    fn render_canvas(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bounds = window.bounds();
        let full_width = (f32::from(bounds.size.width) - 300.0).max(1.0);
        let height = (f32::from(bounds.size.height) - 44.0).max(1.0);
        let frame_count = if matches!(self.view_mode, ViewMode::Columns | ViewMode::Rows) {
            self.frames.len()
        } else {
            1
        };
        let tile_width = if self.view_mode == ViewMode::Columns {
            full_width / frame_count as f32
        } else {
            full_width
        };
        let tile_height = if self.view_mode == ViewMode::Rows {
            height / frame_count as f32
        } else {
            height
        };
        let indices: Vec<usize> = match self.view_mode {
            ViewMode::Columns | ViewMode::Rows => (0..self.frames.len()).collect(),
            ViewMode::MultiImage => {
                if let Some(target) = self
                    .multi_image_reference(None)
                    .and_then(|frame| frame.source.as_ref()?.wcs.as_ref())
                {
                    self.frames
                        .iter()
                        .enumerate()
                        .filter_map(|(i, frame)| {
                            let wcs = frame.source.as_ref()?.wcs.as_ref()?;
                            wcs.overlay_mapping(target).map(|_| i)
                        })
                        .collect()
                } else {
                    Vec::new()
                }
            }
            ViewMode::Single => vec![self.active_frame_index],
        };
        div()
            .id("image-canvases")
            .flex_1()
            .flex()
            .flex_col()
            .when(self.view_mode != ViewMode::Rows, |el| el.flex_row())
            .when(self.view_mode == ViewMode::MultiImage, |el| el.relative())
            .overflow_hidden()
            .children(indices.into_iter().enumerate().map(|(column, index)| {
                self.render_frame_canvas(
                    index,
                    (tile_width, tile_height),
                    (
                        300.0
                            + if self.view_mode == ViewMode::Columns {
                                column as f32 * tile_width + tile_width / 2.0
                            } else {
                                full_width / 2.0
                            },
                        44.0 + if self.view_mode == ViewMode::Rows {
                            column as f32 * tile_height + tile_height / 2.0
                        } else {
                            height / 2.0
                        },
                    ),
                    cx,
                )
            }))
    }

    fn render_frame_canvas(
        &self,
        frame_index: usize,
        viewport: (f32, f32),
        view_center: (f32, f32),
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let frame = &self.frames[frame_index];
        let frame_id = frame.id;
        let content = if let Some(err) = &frame.error_msg {
            div()
                .text_color(rgb(0xff6b6b))
                .child(err.clone())
                .into_any_element()
        } else if let (Some(render_img), Some(region), Some((width, height))) =
            (&frame.render_image, frame.tile_region, frame.image_info)
        {
            let (target_width, target_height, scale, pan, offset_x, offset_y, scale_x, scale_y) =
                if self.view_mode == ViewMode::MultiImage {
                    let reference = self.multi_image_reference(None).unwrap();
                    let reference_wcs = reference.source.as_ref().unwrap().wcs.as_ref().unwrap();
                    let wcs = frame.source.as_ref().unwrap().wcs.as_ref().unwrap();
                    let (offset_x, offset_y, scale_x, scale_y) =
                        wcs.overlay_mapping(reference_wcs).unwrap();
                    let (target_width, target_height) = reference.image_info.unwrap();
                    (
                        target_width,
                        target_height,
                        reference.fit_scale * reference.zoom,
                        reference.pan,
                        offset_x as f32,
                        offset_y as f32,
                        scale_x as f32,
                        scale_y as f32,
                    )
                } else {
                    (
                        width,
                        height,
                        frame.fit_scale * frame.zoom,
                        frame.pan,
                        0.0,
                        0.0,
                        1.0,
                        1.0,
                    )
                };
            let left = (region.x as f32 * scale_x + offset_x + region.width as f32 * scale_x / 2.0
                - target_width as f32 / 2.0)
                * scale
                + pan.0;
            let top = (target_height as f32 / 2.0
                - (region.y as f32 * scale_y + offset_y + region.height as f32 * scale_y / 2.0))
                * scale
                + pan.1;
            div()
                .relative()
                .left(px(left))
                .top(px(top))
                .w(px(region.width as f32 * scale_x * scale))
                .h(px(region.height as f32 * scale_y * scale))
                .child(
                    img(render_img.clone())
                        .object_fit(ObjectFit::Contain)
                        .size_full(),
                )
                .into_any_element()
        } else {
            div()
                .text_color(rgb(0x444466))
                .child(if frame.loading_file {
                    "Loading FITS image..."
                } else {
                    "Empty frame"
                })
                .into_any_element()
        };

        div()
            .id(("image-canvas", frame_id))
            .when(self.view_mode == ViewMode::MultiImage, |el| {
                el.absolute().top_0().left_0().w_full().h_full()
            })
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(0x263244))
            .child(content)
            .on_scroll_wheel(
                cx.listener(move |this, event: &ScrollWheelEvent, _window, cx| {
                    let target_frame_id = if this.view_mode == ViewMode::MultiImage {
                        let hovered_frame_id = this
                            .multi_image_pixel_at((
                                f32::from(event.position.x) - view_center.0,
                                f32::from(event.position.y) - view_center.1,
                            ))
                            .map(|(id, _, _)| id)
                            .or_else(|| {
                                this.multi_image_reference(None).map(|frame| frame.id)
                            });
                        if hovered_frame_id != Some(frame_id) {
                            return;
                        }
                        frame_id
                    } else {
                        frame_id
                    };
                    let Some(index) = this.activate_frame_id(target_frame_id, cx) else {
                        return;
                    };
                    let delta = match event.delta {
                        ScrollDelta::Lines(point) => point.y,
                        ScrollDelta::Pixels(point) => f32::from(point.y) / 40.0,
                    };
                    let (region, scale) = {
                        let frame = &mut this.frames[index];
                        let old_zoom = frame.zoom;
                        frame.zoom = (old_zoom * 1.1_f32.powf(delta)).clamp(MIN_ZOOM, MAX_ZOOM);
                        let ratio = frame.zoom / old_zoom;
                        frame.pan.0 *= ratio;
                        frame.pan.1 *= ratio;
                        (
                            frame.region_for_viewport(viewport, VIEWPORT_REGION_SCALE),
                            frame.fit_scale * frame.zoom,
                        )
                    };
                    this.schedule_histogram_update(cx);
                    if this.wcs_lock {
                        this.sync_wcs_lock_from(frame_id, cx);
                    } else if this.view_mode == ViewMode::MultiImage {
                        this.sync_wcs_lock_from(frame_id, cx);
                    } else if let Some(region) = region {
                        this.request_region_for(frame_id, region, scale, cx);
                    }
                    if this.frames[this.active_frame_index].id == frame_id {
                        this.refresh_cursor_readout();
                    }
                    cx.notify();
                }),
            )
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, _window, cx| {
                    let position = (f32::from(event.position.x), f32::from(event.position.y));
                    if this.view_mode == ViewMode::MultiImage {
                        let hovered_frame_id = this
                            .multi_image_pixel_at((
                                position.0 - view_center.0,
                                position.1 - view_center.1,
                            ))
                            .map(|(id, _, _)| id)
                            .or_else(|| {
                                this.multi_image_reference(None).map(|frame| frame.id)
                            });
                        if hovered_frame_id != Some(frame_id) {
                            return;
                        }
                    }
                    if this.activate_frame_id(frame_id, cx).is_none() {
                        return;
                    }
                    this.active_limit = None;
                    this.limit_selection = None;
                    this.limit_selection_anchor = None;
                    this.pan_dragging = true;
                    this.pan_drag_frame_id = Some(frame_id);
                    this.histogram_pending = true;
                    this.histogram_generation = this.histogram_generation.wrapping_add(1);
                    this.last_mouse = Some(position);
                    this.cursor_view =
                        Some((position.0 - view_center.0, position.1 - view_center.1));
                    this.refresh_cursor_readout();
                    cx.notify();
                }),
            )
            .on_mouse_move(
                cx.listener(move |this, event: &MouseMoveEvent, _window, cx| {
                    let position = (f32::from(event.position.x), f32::from(event.position.y));
                    let frame_id = if this.view_mode == ViewMode::MultiImage && !this.pan_dragging {
                        let Some((frame_id, _, _)) = this.multi_image_pixel_at((
                            position.0 - view_center.0,
                            position.1 - view_center.1,
                        )) else {
                            this.cursor_view = Some((
                                position.0 - view_center.0,
                                position.1 - view_center.1,
                            ));
                            this.refresh_cursor_readout();
                            cx.notify();
                            return;
                        };
                        frame_id
                    } else {
                        frame_id
                    };
                    let Some(frame_index) =
                        this.frames.iter().position(|frame| frame.id == frame_id)
                    else {
                        return;
                    };
                    if !this.pan_dragging && this.view_mode != ViewMode::Single {
                        this.activate_frame_id(frame_id, cx);
                    }
                    if this.pan_dragging
                        && event.dragging()
                        && this.pan_drag_frame_id == Some(frame_id)
                    {
                        if let Some(last) = this.last_mouse {
                            let frame = &mut this.frames[frame_index];
                            frame.pan.0 += position.0 - last.0;
                            frame.pan.1 += position.1 - last.1;
                        }
                        this.last_mouse = Some(position);
                        this.cursor_view =
                            Some((position.0 - view_center.0, position.1 - view_center.1));
                        let (region, scale) = {
                            let frame = &this.frames[frame_index];
                            (
                                frame.region_for_viewport(viewport, VIEWPORT_REGION_SCALE),
                                frame.fit_scale * frame.zoom,
                            )
                        };
                        if this.wcs_lock {
                            this.sync_wcs_lock_from(frame_id, cx);
                        } else if this.view_mode == ViewMode::MultiImage {
                            this.sync_wcs_lock_from(frame_id, cx);
                        } else if let Some(region) = region {
                            this.request_region_for(frame_id, region, scale, cx);
                        }
                        if this.frames[this.active_frame_index].id == frame_id {
                            this.refresh_cursor_readout();
                        }
                    } else if this.frames[this.active_frame_index].id == frame_id
                        || this.view_mode == ViewMode::MultiImage
                    {
                        this.cursor_view =
                            Some((position.0 - view_center.0, position.1 - view_center.1));
                        this.refresh_cursor_readout();
                    }
                    cx.notify();
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _event: &MouseUpEvent, _window, cx| this.finish_pan(cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _event: &MouseUpEvent, _window, cx| this.finish_pan(cx)),
            )
    }
}

fn format_limit(value: f64) -> String {
    format!("{value:.6}")
}

fn nonzero_limits((low, high): (f64, f64)) -> (f64, f64) {
    if low == high {
        (low, high + low.abs().max(1.0) * 1e-10)
    } else {
        (low, high)
    }
}

fn numeric_text(text: &str) -> String {
    text.chars()
        .filter(|character| {
            character.is_ascii_digit() || matches!(character, '.' | '-' | '+' | 'e' | 'E')
        })
        .collect()
}

fn delete_limit_character(
    text: &mut String,
    cursor: &mut usize,
    selection: &mut Option<Range<usize>>,
    anchor: &mut Option<usize>,
    backwards: bool,
) {
    if let Some(range) = selection.take() {
        text.replace_range(range.clone(), "");
        *cursor = range.start;
        *anchor = None;
    } else if backwards && *cursor > 0 {
        text.remove(*cursor - 1);
        *cursor -= 1;
    } else if !backwards && *cursor < text.len() {
        text.remove(*cursor);
    }
}

fn histogram_region_bins(
    values: &[f64],
    sample_size: (usize, usize),
    tile: ImageRegion,
    stride: (usize, usize),
    visible: ImageRegion,
    bins: usize,
) -> (Vec<usize>, (f64, f64)) {
    if bins == 0 {
        return (Vec::new(), (0.0, 1.0));
    }
    let xs = sample_range(
        visible.x,
        visible.width,
        tile.x,
        tile.width,
        stride.0,
        sample_size.0,
    );
    let ys = sample_range(
        visible.y,
        visible.height,
        tile.y,
        tile.height,
        stride.1,
        sample_size.1,
    );
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for y in ys.clone() {
        for x in xs.clone() {
            let value = values[y * sample_size.0 + x];
            if value.is_finite() {
                minimum = minimum.min(value);
                maximum = maximum.max(value);
            }
        }
    }
    if !minimum.is_finite() {
        return (vec![0; bins], (0.0, 1.0));
    }

    let mut histogram = vec![0; bins];
    for y in ys {
        for x in xs.clone() {
            let value = values[y * sample_size.0 + x];
            if value.is_finite() {
                let index = if maximum == minimum {
                    bins / 2
                } else {
                    (((value - minimum) / (maximum - minimum) * bins as f64) as usize).min(bins - 1)
                };
                histogram[index] += 1;
            }
        }
    }
    (histogram, (minimum, maximum))
}

fn histogram_regions_bins(
    regions: &[(&[f64], (usize, usize), ImageRegion, (usize, usize), ImageRegion)],
    bins: usize,
) -> (Vec<usize>, (f64, f64)) {
    if bins == 0 {
        return (Vec::new(), (0.0, 1.0));
    }
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for (values, sample_size, tile, stride, visible) in regions {
        let xs = sample_range(
            visible.x,
            visible.width,
            tile.x,
            tile.width,
            stride.0,
            sample_size.0,
        );
        let ys = sample_range(
            visible.y,
            visible.height,
            tile.y,
            tile.height,
            stride.1,
            sample_size.1,
        );
        for y in ys {
            for x in xs.clone() {
                let value = values[y * sample_size.0 + x];
                if value.is_finite() {
                    minimum = minimum.min(value);
                    maximum = maximum.max(value);
                }
            }
        }
    }
    if !minimum.is_finite() {
        return (vec![0; bins], (0.0, 1.0));
    }

    let mut histogram = vec![0; bins];
    for (values, sample_size, tile, stride, visible) in regions {
        let xs = sample_range(
            visible.x,
            visible.width,
            tile.x,
            tile.width,
            stride.0,
            sample_size.0,
        );
        let ys = sample_range(
            visible.y,
            visible.height,
            tile.y,
            tile.height,
            stride.1,
            sample_size.1,
        );
        for y in ys {
            for x in xs.clone() {
                let value = values[y * sample_size.0 + x];
                if value.is_finite() {
                    let index = if maximum == minimum {
                        bins / 2
                    } else {
                        (((value - minimum) / (maximum - minimum) * bins as f64) as usize)
                            .min(bins - 1)
                    };
                    histogram[index] += 1;
                }
            }
        }
    }
    (histogram, (minimum, maximum))
}

fn sample_range(
    visible_start: usize,
    visible_len: usize,
    tile_start: usize,
    tile_len: usize,
    stride: usize,
    sample_count: usize,
) -> std::ops::Range<usize> {
    let start = visible_start.max(tile_start);
    let end = (visible_start + visible_len).min(tile_start + tile_len);
    if start >= end {
        return 0..0;
    }
    let local_start = start - tile_start;
    let local_end = end - tile_start;
    let first = local_start / stride + usize::from(local_start % stride != 0);
    let after_last = local_end / stride + usize::from(local_end % stride != 0);
    first.min(sample_count)..after_last.min(sample_count)
}

fn stretch_pixels(
    values: &[f64],
    width: usize,
    height: usize,
    limits: (f64, f64),
    mode: StretchMode,
    color_map: ColorMap,
) -> Vec<u8> {
    let raw_range = limits.1 - limits.0;
    let range = if raw_range.abs() < 1e-10 {
        if raw_range.is_sign_negative() {
            -1e-10
        } else {
            1e-10
        }
    } else {
        raw_range
    };
    let mut pixels = Vec::with_capacity(values.len() * 4);
    for value in values {
        let normalized = ((*value - limits.0) / range).clamp(0.0, 1.0);
        let scaled = match mode {
            StretchMode::Linear => normalized,
            StretchMode::Log => (1.0 + 1000.0 * normalized).ln() / 1001.0_f64.ln(),
            StretchMode::Asinh => (10.0 * normalized).asinh() / 10.0_f64.asinh(),
        };
        let (red, green, blue) = match color_map {
            ColorMap::Gray => {
                let gray = (scaled * 255.0) as u8;
                (gray, gray, gray)
            }
            ColorMap::Ds9A => ds9_a_color(scaled),
        };
        // RenderImage stores BGRA; GPUI's normal image loader does this swap.
        pixels.extend_from_slice(&[blue, green, red, 255]);
    }
    flip_rows(pixels, width, height)
}

fn ds9_a_color(value: f64) -> (u8, u8, u8) {
    const COLOR_COUNT: usize = 1024;
    let index = ((value.clamp(0.0, 1.0) * COLOR_COUNT as f64) as usize).min(COLOR_COUNT - 1);
    let x = index as f32 / COLOR_COUNT as f32;
    const RED: &[(f32, f32)] = &[(0.0, 0.0), (0.25, 0.0), (0.5, 1.0), (1.0, 1.0)];
    const GREEN: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.25, 1.0),
        (0.5, 0.0),
        (0.77, 0.0),
        (1.0, 1.0),
    ];
    const BLUE: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.125, 0.0),
        (0.5, 1.0),
        (0.64, 0.5),
        (0.77, 0.0),
        (1.0, 0.0),
    ];
    let sample = |curve: &[(f32, f32)]| {
        let upper = curve
            .iter()
            .position(|(point_x, _)| *point_x >= x)
            .unwrap_or(curve.len() - 1);
        if upper == 0 {
            return (curve[0].1 * u8::MAX as f32) as u8;
        }
        let (x1, y1) = curve[upper];
        let (x0, y0) = curve[upper - 1];
        let slope = (y1 - y0) / (x1 - x0);
        (u8::MAX as f32 * (slope * (x - x0) + y0)) as u8
    };
    (sample(RED), sample(GREEN), sample(BLUE))
}

fn flip_rows(mut pixels: Vec<u8>, width: usize, height: usize) -> Vec<u8> {
    let row_bytes = width * 4;
    for row in 0..height / 2 {
        let opposite = height - 1 - row;
        let (before, after) = pixels.split_at_mut(opposite * row_bytes);
        before[row * row_bytes..(row + 1) * row_bytes].swap_with_slice(&mut after[..row_bytes]);
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::{
        delete_limit_character, histogram_region_bins, stretch_pixels, tile_y_offset,
        visible_y_center, ColorMap, StretchMode, ViewerFrame,
    };
    use crate::fits_loader::ImageRegion;

    #[test]
    fn flipped_fits_y_moves_tiles_and_viewport_in_opposite_screen_direction() {
        let top_half = ImageRegion {
            x: 0,
            y: 50,
            width: 100,
            height: 50,
        };
        let bottom_half = ImageRegion {
            x: 0,
            y: 0,
            width: 100,
            height: 50,
        };

        assert_eq!(visible_y_center(100, 10.0, 2.0), 55.0);
        assert_eq!(tile_y_offset(100, top_half, 2.0, 10.0), -40.0);
        assert_eq!(tile_y_offset(100, bottom_half, 2.0, 10.0), 60.0);
    }

    #[test]
    fn histogram_tracks_the_visible_part_of_a_loaded_tile() {
        let values = [
            0.0, 0.0, 10.0, 12.0, 0.0, 0.0, 10.0, 12.0, 0.0, 0.0, 10.0, 12.0, 0.0, 1.0, 10.0, 12.0,
        ];
        let tile = ImageRegion {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        let left = histogram_region_bins(
            &values,
            (4, 4),
            tile,
            (1, 1),
            ImageRegion { width: 2, ..tile },
            4,
        );
        let right = histogram_region_bins(
            &values,
            (4, 4),
            tile,
            (1, 1),
            ImageRegion {
                x: 2,
                width: 2,
                ..tile
            },
            4,
        );
        assert_eq!(left.1, (0.0, 1.0));
        assert_eq!(right.1, (10.0, 12.0));
        assert_eq!(left.0, [7, 0, 0, 1]);
        assert_eq!(right.0, [4, 0, 0, 4]);
    }

    #[test]
    fn stretches_flip_rows_and_preserve_endpoints() {
        let linear = stretch_pixels(
            &[0.0, 0.5, 1.0, 0.25],
            2,
            2,
            (0.0, 1.0),
            StretchMode::Linear,
            ColorMap::Gray,
        );
        assert_eq!(linear[0], 255); // Top row comes from the high FITS-Y row.
        assert_eq!(linear[4], 63);
        let log = stretch_pixels(
            &[0.0, 0.5, 1.0],
            3,
            1,
            (0.0, 1.0),
            StretchMode::Log,
            ColorMap::Gray,
        );
        let asinh = stretch_pixels(
            &[0.0, 0.5, 1.0],
            3,
            1,
            (0.0, 1.0),
            StretchMode::Asinh,
            ColorMap::Gray,
        );
        assert_eq!(log[0], 0);
        assert_eq!(log[8], 255);
        assert_ne!(log[4], asinh[4]);

        let inverted = stretch_pixels(
            &[0.0, 0.5, 1.0],
            3,
            1,
            (1.0, 0.0),
            StretchMode::Linear,
            ColorMap::Gray,
        );
        assert_eq!((inverted[0], inverted[8]), (255, 0));
    }

    #[test]
    fn ds9_a_uses_the_official_channel_control_points() {
        use super::ds9_a_color;

        assert_eq!(ds9_a_color(0.0), (0, 0, 0));
        assert_eq!(ds9_a_color(0.25), (0, 255, 255));
        assert_eq!(ds9_a_color(0.5), (255, 0, 255));
        assert_eq!(ds9_a_color(1.0), (255, 255, 0));
    }

    #[test]
    fn backspace_deletes_one_character_at_the_cursor() {
        let mut text = "123.4".to_string();
        let mut cursor = 4;
        let mut selection = None;
        let mut anchor = None;

        delete_limit_character(&mut text, &mut cursor, &mut selection, &mut anchor, true);

        assert_eq!(text, "1234");
        assert_eq!(cursor, 3);
    }

    #[test]
    fn new_frame_starts_empty() {
        let frame = ViewerFrame::new(1);
        assert!(frame.source.is_none());
        assert!(frame.image_info.is_none());
        assert!(frame.header.is_empty());
    }
}

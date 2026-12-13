//! WASM bindings: a thin, allocation-conscious layer over tracear-core.
//! All heavy lifting stays in the core crate; this file only converts types.

use tracear_core::brief::Descriptor;
use tracear_core::image::GrayImage;
use nalgebra::Matrix3;
use tracear_core::marker::{compile_marker, CompileConfig, CompiledMarker};
use tracear_core::pipeline::{DetectionRecord, MarkerStatus, MatchRecord, Pipeline};
use tracear_core::roi::Roi;
use tracear_core::session::{Session, SessionConfig, SessionResult};
use wasm_bindgen::prelude::*;

/// A 256-bit descriptor as 8 little-endian u32 words (WGSL has no u64).
fn descriptor_words(d: &Descriptor) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, w) in d.iter().enumerate() {
        out[i * 2] = (*w & 0xffff_ffff) as u32;
        out[i * 2 + 1] = (*w >> 32) as u32;
    }
    out
}

/// Grayscale straight from a video frame's Y (luma) plane — no color
/// conversion, no canvas readback. `stride` is the plane's row pitch in
/// bytes (>= width). String errors: JsValue must not be constructed in
/// native unit tests (wasm-bindgen panics outside a JS host).
fn gray_from_y_plane(y: &[u8], stride: usize, w: usize, h: usize) -> Result<GrayImage, String> {
    if stride < w || h == 0 || y.len() < stride * (h - 1) + w {
        return Err("y-plane buffer/stride does not match dimensions".into());
    }
    if stride == w {
        return Ok(GrayImage::from_vec(w, h, y[..w * h].to_vec()));
    }
    let mut data = Vec::with_capacity(w * h);
    for row in 0..h {
        data.extend_from_slice(&y[row * stride..row * stride + w]);
    }
    Ok(GrayImage::from_vec(w, h, data))
}

fn rgba_to_gray(rgba: &[u8], w: usize, h: usize) -> Result<GrayImage, String> {
    if rgba.len() != w * h * 4 {
        return Err("rgba buffer size does not match width*height*4".into());
    }
    let mut data = Vec::with_capacity(w * h);
    for px in rgba.chunks_exact(4) {
        // Rec. 601 luma, integer approximation.
        let g = (px[0] as u32 * 77 + px[1] as u32 * 150 + px[2] as u32 * 29) >> 8;
        data.push(g as u8);
    }
    Ok(GrayImage::from_vec(w, h, data))
}

/// Values per marker in a result buffer:
/// [status (0 not found / 1 detected / 2 tracked),
///  h00..h22 (marker px -> frame px),
///  nGood, nTotal, quality,
///  poseValid,
///  qx, qy, qz, qw            (marker-object -> OpenCV-camera rotation),
///  tx, ty, tz                (translation, physical units),
///  vx, vy, vz                (filtered linear velocity, units/s),
///  wx, wy, wz                (body-frame angular velocity, rad/s),
///  posLagS, rotLagS          (filter group delay, seconds),
///  rqx, rqy, rqz, rqw        (raw un-filtered rotation),
///  rtx, rty, rtz             (raw un-filtered translation),
///  focalRatio                (current f / long_side estimate)]
pub const RESULT_STRIDE: usize = 37;

fn encode_results(results: &[SessionResult], focal_ratio: f64, out: &mut Vec<f64>) {
    for r in results {
        out.push(match r.tracking.status {
            MarkerStatus::NotFound => 0.0,
            MarkerStatus::Detected => 1.0,
            MarkerStatus::Tracked => 2.0,
        });
        match &r.tracking.homography {
            Some(h) => {
                for row in 0..3 {
                    for col in 0..3 {
                        out.push(h[(row, col)]);
                    }
                }
            }
            None => out.extend_from_slice(&[0.0; 9]),
        }
        out.push(r.tracking.n_good as f64);
        out.push(r.tracking.n_total as f64);
        out.push(r.tracking.quality as f64);
        match (&r.pose, &r.raw) {
            (Some(p), Some(raw)) => {
                out.push(1.0);
                let q = p.rotation.quaternion();
                out.extend_from_slice(&[q.i, q.j, q.k, q.w]);
                out.extend_from_slice(&[p.translation.x, p.translation.y, p.translation.z]);
                out.extend_from_slice(&[p.velocity.x, p.velocity.y, p.velocity.z]);
                out.extend_from_slice(&[p.angular_velocity.x, p.angular_velocity.y, p.angular_velocity.z]);
                out.extend_from_slice(&[p.pos_lag_s, p.rot_lag_s]);
                let rq = raw.rotation.quaternion();
                out.extend_from_slice(&[rq.i, rq.j, rq.k, rq.w]);
                out.extend_from_slice(&[raw.translation.x, raw.translation.y, raw.translation.z]);
            }
            _ => out.extend_from_slice(&[0.0; 23]),
        }
        out.push(focal_ratio);
    }
}

/// Crop a rectangle from a Y plane (stride-aware) and area-downscale it.
fn gray_from_y_plane_roi(
    y: &[u8],
    stride: usize,
    src_w: usize,
    src_h: usize,
    roi: &Roi,
    out_w: usize,
    out_h: usize,
) -> Result<GrayImage, String> {
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return Err("roi y-plane: zero dimension".into());
    }
    if stride < src_w || y.len() < stride * (src_h - 1) + src_w {
        return Err("y-plane buffer/stride does not match dimensions".into());
    }
    let x0 = (roi.x * src_w as f64).floor().clamp(0.0, (src_w - 1) as f64) as usize;
    let y0 = (roi.y * src_h as f64).floor().clamp(0.0, (src_h - 1) as f64) as usize;
    let x1 = ((roi.x + roi.width) * src_w as f64)
        .ceil()
        .clamp((x0 + 1) as f64, src_w as f64) as usize;
    let y1 = ((roi.y + roi.height) * src_h as f64)
        .ceil()
        .clamp((y0 + 1) as f64, src_h as f64) as usize;
    let (rw, rh) = (x1 - x0, y1 - y0);
    let mut data = Vec::with_capacity(rw * rh);
    for row in 0..rh {
        let start = (y0 + row) * stride + x0;
        data.extend_from_slice(&y[start..start + rw]);
    }
    let gray = GrayImage::from_vec(rw, rh, data);
    Ok(if gray.w == out_w && gray.h == out_h {
        gray
    } else {
        gray.resize_area(out_w, out_h)
    })
}

/// Crop a normalized ROI from an RGBA frame and area-downscale it.
fn rgba_to_gray_roi(
    rgba: &[u8],
    width: usize,
    height: usize,
    roi: &Roi,
    out_w: usize,
    out_h: usize,
) -> Result<GrayImage, String> {
    if rgba.len() != width * height * 4 {
        return Err("rgba buffer size does not match width*height*4".into());
    }
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err("roi rgba: zero dimension".into());
    }
    let x0 = (roi.x * width as f64).floor().clamp(0.0, (width - 1) as f64) as usize;
    let y0 = (roi.y * height as f64).floor().clamp(0.0, (height - 1) as f64) as usize;
    let x1 = ((roi.x + roi.width) * width as f64)
        .ceil()
        .clamp((x0 + 1) as f64, width as f64) as usize;
    let y1 = ((roi.y + roi.height) * height as f64)
        .ceil()
        .clamp((y0 + 1) as f64, height as f64) as usize;
    let (rw, rh) = (x1 - x0, y1 - y0);
    let mut data = Vec::with_capacity(rw * rh);
    for row in 0..rh {
        let base = ((y0 + row) * width + x0) * 4;
        for col in 0..rw {
            let px = &rgba[base + col * 4..base + col * 4 + 4];
            let g = (px[0] as u32 * 77 + px[1] as u32 * 150 + px[2] as u32 * 29) >> 8;
            data.push(g as u8);
        }
    }
    let gray = GrayImage::from_vec(rw, rh, data);
    Ok(if gray.w == out_w && gray.h == out_h {
        gray
    } else {
        gray.resize_area(out_w, out_h)
    })
}

/// Values per external detection: [marker, h00..h22, inliers, matches].
pub const DETECTION_STRIDE: usize = 12;

fn encode_detections(records: &[DetectionRecord], out: &mut Vec<f64>) {
    for r in records {
        out.push(r.marker as f64);
        for row in 0..3 {
            for col in 0..3 {
                out.push(r.homography[(row, col)]);
            }
        }
        out.push(r.inliers as f64);
        out.push(r.matches as f64);
    }
}

#[wasm_bindgen]
pub struct Engine {
    session: Session,
    /// Optional normalized ROI for digital zoom.
    roi: Option<Roi>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Engine {
        Engine { session: Session::new(SessionConfig::default()), roi: None }
    }

    /// Enable ROI digital zoom. Coordinates are normalized to the full
    /// process frame. Homographies/poses remain in full-frame coordinates.
    pub fn set_roi(&mut self, x: f64, y: f64, width: f64, height: f64) -> Result<(), JsValue> {
        let roi = Roi::sanitize(x, y, width, height)
            .ok_or_else(|| JsValue::from_str("invalid ROI (needs finite, positive, at least 2% of frame)"))?;
        self.roi = Some(roi);
        Ok(())
    }

    pub fn clear_roi(&mut self) {
        self.roi = None;
    }

    /// Current ROI as [x, y, width, height], or an empty array.
    pub fn roi(&self) -> Vec<f64> {
        self.roi
            .map(|r| vec![r.x, r.y, r.width, r.height])
            .unwrap_or_default()
    }

    /// Add a compiled `.tracear` marker with its physical width (meters, or
    /// any unit — poses come out in the same unit; pass 1.0 if unknown).
    /// Returns the marker index.
    pub fn add_marker(&mut self, bytes: &[u8], physical_width: f64) -> Result<u32, JsValue> {
        let m = CompiledMarker::from_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        Ok(self.session.add_marker(m, physical_width) as u32)
    }

    /// Add every marker contained in a `.tracear` file — a single-marker file
    /// or a multi-marker pack. `physical_widths` supplies widths for the
    /// contained markers in order; missing entries default to 1.0. Returns
    /// the assigned marker indices.
    pub fn add_markers(&mut self, bytes: &[u8], physical_widths: &[f64]) -> Result<Vec<u32>, JsValue> {
        let markers = tracear_core::marker::load_all(bytes).map_err(|e| JsValue::from_str(&e))?;
        let mut indices = Vec::with_capacity(markers.len());
        for (i, m) in markers.into_iter().enumerate() {
            let w = physical_widths.get(i).copied().unwrap_or(1.0);
            indices.push(self.session.add_marker(m, w) as u32);
        }
        Ok(indices)
    }

    pub fn marker_count(&self) -> u32 {
        self.session.marker_count() as u32
    }

    /// Marker native size as [width, height] for overlay drawing.
    pub fn marker_size(&self, index: u32) -> Vec<u32> {
        match self.session.marker(index as usize) {
            Some(m) => vec![m.width, m.height],
            None => vec![],
        }
    }

    /// Max full-detection attempts per frame across all lost markers.
    /// 0 disables new detections (tracking still runs).
    pub fn set_max_detect_per_frame(&mut self, n: u32) {
        self.session.pipeline.schedule.max_per_frame = n as usize;
    }

    /// Cap on recently-lost markers retried per frame (within the budget).
    pub fn set_priority_attempts(&mut self, n: u32) {
        self.session.pipeline.schedule.priority_attempts = n as usize;
    }

    /// Cap the number of simultaneously tracked markers (0 = unlimited).
    /// With 1 the session is exclusive: once a target is acquired, no other
    /// detection runs at all until it is lost — the cheapest and steadiest
    /// mode for "one target at a time" experiences.
    pub fn set_max_tracked(&mut self, n: u32) {
        self.session.pipeline.schedule.max_tracked = n as usize;
    }

    /// Freeze the focal estimate at `ratio` (f / long side), e.g. from the
    /// camera's hardware intrinsics and current zoom. Non-finite or
    /// non-positive values clear the lock and resume self-calibration.
    pub fn set_focal_ratio(&mut self, ratio: f64) {
        self.session.set_focal_ratio(ratio);
    }

    /// Current served focal ratio (f / long side), locked or calibrated.
    pub fn focal_ratio(&self) -> f64 {
        self.session.focal_ratio()
    }

    /// Whether the focal ratio is currently locked by the caller.
    pub fn is_focal_locked(&self) -> bool {
        self.session.is_focal_locked()
    }

    /// Drop all tracking/filter state (e.g. when the camera stops).
    pub fn reset(&mut self) {
        self.session.reset();
    }

    /// Stateful processing of a live RGBA frame: detect<->track, pose
    /// estimation, SE(3) filtering. `timestamp` is the frame's capture time
    /// in ms (performance.now() domain). Returns RESULT_STRIDE f64 values
    /// per marker (see constant above).
    pub fn process_rgba(&mut self, rgba: &[u8], width: u32, height: u32, timestamp: f64) -> Result<Vec<f64>, JsValue> {
        let gray = rgba_to_gray(rgba, width as usize, height as usize).map_err(|e| JsValue::from_str(&e))?;
        let results = self.session.process(&gray, timestamp);
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// Stateful processing straight from a camera VideoFrame's Y plane
    /// (WebCodecs fast path): the luma plane IS the grayscale image. The
    /// frame is area-downscaled in here to exactly (out_width, out_height),
    /// so the returned homographies live in that pixel space.
    #[allow(clippy::too_many_arguments)]
    pub fn process_yplane(
        &mut self,
        y: &[u8],
        stride: u32,
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        timestamp: f64,
    ) -> Result<Vec<f64>, JsValue> {
        let gray = gray_from_y_plane(y, stride as usize, width as usize, height as usize).map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        let results = self.session.process(&gray, timestamp);
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// ROI digital-zoom frame from a VideoFrame Y plane. `out_width`/`out_height`
    /// are the processed ROI size; the full-frame homographies are returned.
    #[allow(clippy::too_many_arguments)]
    pub fn process_roi_yplane(
        &mut self,
        y: &[u8],
        stride: u32,
        width: u32,
        height: u32,
        full_width: u32,
        full_height: u32,
        out_width: u32,
        out_height: u32,
        timestamp: f64,
    ) -> Result<Vec<f64>, JsValue> {
        let roi = self
            .roi
            .ok_or_else(|| JsValue::from_str("process_roi_yplane: ROI not set"))?;
        let gray = gray_from_y_plane_roi(
            y,
            stride as usize,
            width as usize,
            height as usize,
            &roi,
            out_width as usize,
            out_height as usize,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        let results = self.session.process_roi(
            &gray,
            timestamp,
            full_width as usize,
            full_height as usize,
            Some(roi),
        );
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// ROI digital-zoom frame from RGBA (fallback path).
    #[allow(clippy::too_many_arguments)]
    pub fn process_roi_rgba(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        full_width: u32,
        full_height: u32,
        out_width: u32,
        out_height: u32,
        timestamp: f64,
    ) -> Result<Vec<f64>, JsValue> {
        let roi = self
            .roi
            .ok_or_else(|| JsValue::from_str("process_roi_rgba: ROI not set"))?;
        let gray = rgba_to_gray_roi(
            rgba,
            width as usize,
            height as usize,
            &roi,
            out_width as usize,
            out_height as usize,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        let results = self.session.process_roi(
            &gray,
            timestamp,
            full_width as usize,
            full_height as usize,
            Some(roi),
        );
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// One-shot ROI detection on RGBA (detectImage path).
    #[allow(clippy::too_many_arguments)]
    pub fn detect_roi_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        full_width: u32,
        full_height: u32,
        out_width: u32,
        out_height: u32,
    ) -> Result<Vec<f64>, JsValue> {
        let roi = self
            .roi
            .ok_or_else(|| JsValue::from_str("detect_roi_rgba: ROI not set"))?;
        let gray = rgba_to_gray_roi(
            rgba,
            width as usize,
            height as usize,
            &roi,
            out_width as usize,
            out_height as usize,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        let results = self.session.detect_only_roi(
            &gray,
            full_width as usize,
            full_height as usize,
            Some(roi),
        );
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// Tracking-only frame for the two-worker architecture: no frame-feature
    /// extraction and no matching. Query `last_detect_indices` and hand those
    /// markers to a detector worker; apply its results with `apply_detections`.
    pub fn process_tracking_rgba(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        timestamp: f64,
    ) -> Result<Vec<f64>, JsValue> {
        let gray = rgba_to_gray(rgba, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let results = self.session.process_tracking(&gray, timestamp);
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// Tracking-only from a VideoFrame Y plane; `out_width`/`out_height` is
    /// the tracking process size. See [`process_tracking_rgba`](Self::process_tracking_rgba).
    #[allow(clippy::too_many_arguments)]
    pub fn process_tracking_yplane(
        &mut self,
        y: &[u8],
        stride: u32,
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        timestamp: f64,
    ) -> Result<Vec<f64>, JsValue> {
        let gray = gray_from_y_plane(y, stride as usize, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        let results = self.session.process_tracking(&gray, timestamp);
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    /// Markers the tracking scheduler wants an external detector to attempt
    /// on the frame just processed by `process_tracking_*`.
    pub fn last_detect_indices(&self) -> Vec<u32> {
        self.session
            .pipeline
            .last_detect_indices
            .iter()
            .map(|&i| i as u32)
            .collect()
    }

    /// Apply external detections to the tracking state. Records are 12 f64
    /// each ([marker, h00..h22, inliers, matches]) in the detector's pixel
    /// space; they are rescaled to `frame_width`/`frame_height` (the tracking
    /// process size). `timestamp` is the detector frame's capture time.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_detections(
        &mut self,
        records: &[f64],
        det_width: u32,
        det_height: u32,
        frame_width: u32,
        frame_height: u32,
        timestamp: f64,
    ) -> Result<(), JsValue> {
        if det_width == 0 || det_height == 0 || frame_width == 0 || frame_height == 0 {
            return Err(JsValue::from_str("apply_detections: zero frame dimension"));
        }
        if records.len() % DETECTION_STRIDE != 0 {
            return Err(JsValue::from_str("apply_detections: record buffer not a multiple of 12"));
        }
        let sx = frame_width as f64 / det_width as f64;
        let sy = frame_height as f64 / det_height as f64;
        let scale = Matrix3::new(sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0);
        let mut parsed = Vec::with_capacity(records.len() / DETECTION_STRIDE);
        for c in records.chunks_exact(DETECTION_STRIDE) {
            let marker = c[0];
            if !(0.0..=(u32::MAX as f64)).contains(&marker) {
                continue;
            }
            let h = Matrix3::new(
                c[1], c[2], c[3],
                c[4], c[5], c[6],
                c[7], c[8], c[9],
            );
            if !h.iter().all(|v| v.is_finite()) {
                continue;
            }
            let inliers = c[10].max(0.0).min(u32::MAX as f64) as u32;
            let matches = c[11].max(0.0).min(u32::MAX as f64) as u32;
            parsed.push(DetectionRecord {
                marker: marker as u32,
                homography: scale * h,
                inliers,
                matches,
            });
        }
        self.session.apply_detections(timestamp, &parsed);
        Ok(())
    }

    /// Stateless one-shot detection (detectImage API): raw un-filtered pose,
    /// zero velocities. Same result layout.
    pub fn detect_rgba(&self, rgba: &[u8], width: u32, height: u32) -> Result<Vec<f64>, JsValue> {
        let gray = rgba_to_gray(rgba, width as usize, height as usize).map_err(|e| JsValue::from_str(&e))?;
        let results = self.session.detect_only(&gray);
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        Ok(out)
    }

    // --- begin/end split: lets an external (GPU) matcher run between the
    // frame-side feature extraction and the RANSAC/pose tail. The CPU path
    // (process_rgba / process_yplane) is unchanged and is the fallback.

    /// Phase A on an RGBA frame: tracking + detection scheduling + shared
    /// feature extraction. Inspect the work with `pending_*` getters, then
    /// call `process_end` (external matches) or `process_end_cpu`.
    pub fn process_begin_rgba(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        timestamp: f64,
    ) -> Result<(), JsValue> {
        let gray = rgba_to_gray(rgba, width as usize, height as usize).map_err(|e| JsValue::from_str(&e))?;
        self.session.process_begin(&gray, timestamp);
        Ok(())
    }

    /// Phase A from a VideoFrame Y plane; see [`process_yplane`](Self::process_yplane).
    #[allow(clippy::too_many_arguments)]
    pub fn process_begin_yplane(
        &mut self,
        y: &[u8],
        stride: u32,
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        timestamp: f64,
    ) -> Result<(), JsValue> {
        let gray = gray_from_y_plane(y, stride as usize, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        self.session.process_begin(&gray, timestamp);
        Ok(())
    }

    /// Descriptors of the pending frame, 8 u32 words each (Q × 8).
    pub fn pending_descriptors(&self) -> Vec<u32> {
        match self.session.pipeline.pending_features() {
            Some(f) => {
                let mut out = Vec::with_capacity(f.descriptors.len() * 8);
                for d in &f.descriptors {
                    out.extend_from_slice(&descriptor_words(d));
                }
                out
            }
            None => Vec::new(),
        }
    }

    /// Marker indices that need detection this frame.
    pub fn pending_attempts(&self) -> Vec<u32> {
        self.session.pipeline.pending_attempts().iter().map(|&i| i as u32).collect()
    }

    /// Trained descriptor count per pending attempt (same order as attempts).
    pub fn pending_train_counts(&self) -> Vec<u32> {
        self.session
            .pipeline
            .pending_attempts()
            .iter()
            .map(|&i| self.session.marker(i).map(|m| m.descriptors.len() as u32).unwrap_or(0))
            .collect()
    }

    /// A marker's descriptors as 8 u32 words each (upload once, keep on GPU).
    pub fn marker_descriptors(&self, index: u32) -> Vec<u32> {
        match self.session.marker(index as usize) {
            Some(m) => {
                let mut out = Vec::with_capacity(m.descriptors.len() * 8);
                for d in &m.descriptors {
                    out.extend_from_slice(&descriptor_words(d));
                }
                out
            }
            None => Vec::new(),
        }
    }

    /// A marker's descriptor positions as [x, y] f32 pairs (marker space).
    pub fn marker_positions(&self, index: u32) -> Vec<f32> {
        match self.session.marker(index as usize) {
            Some(m) => {
                let mut out = Vec::with_capacity(m.positions.len() * 2);
                for &(x, y) in &m.positions {
                    out.push(x);
                    out.push(y);
                }
                out
            }
            None => Vec::new(),
        }
    }

    /// Matching constants: [max distance, ratio, second-best min distance px].
    pub fn detector_params(&self) -> Vec<f64> {
        let c = &self.session.pipeline.detector_config;
        vec![c.match_max_dist as f64, c.match_ratio as f64, c.second_dist_px as f64]
    }

    /// Phase B with externally computed matches: flat records
    /// `[marker, query, train, distance]` (u32). Returns the same layout as
    /// `process_rgba`.
    pub fn process_end(&mut self, records: &[u32]) -> Vec<f64> {
        let (chunks, _) = records.as_chunks::<4>();
        let recs: Vec<MatchRecord> = chunks
            .iter()
            .map(|c| MatchRecord { marker: c[0], query: c[1], train: c[2], distance: c[3] })
            .collect();
        let results = self.session.process_end(&recs);
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        out
    }

    /// Phase B with in-engine matching (CPU fallback for the split path).
    pub fn process_end_cpu(&mut self) -> Vec<f64> {
        let results = self.session.process_end_cpu();
        let mut out = Vec::with_capacity(results.len() * RESULT_STRIDE);
        encode_results(&results, self.session.focal_ratio(), &mut out);
        out
    }
}

/// Stateless detector used by the second (detection) worker. It owns marker
/// descriptors and the detector config only; no tracking, scheduling,
/// filtering or duplicate suppression.
#[wasm_bindgen]
pub struct Detector {
    pipeline: Pipeline,
}

impl Default for Detector {
    fn default() -> Self {
        Self::new()
    }
}

impl Detector {
    fn detect_gray(&self, gray: &GrayImage, attempts: &[u32]) -> Vec<f64> {
        let attempts: Vec<usize> = attempts.iter().map(|&i| i as usize).collect();
        let records = self.pipeline.detect_frame(gray, &attempts);
        let mut out = Vec::with_capacity(records.len() * DETECTION_STRIDE);
        encode_detections(&records, &mut out);
        out
    }
}

#[wasm_bindgen]
impl Detector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Detector {
        Detector { pipeline: Pipeline::new() }
    }

    pub fn add_marker(&mut self, bytes: &[u8]) -> Result<u32, JsValue> {
        let marker = CompiledMarker::from_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        Ok(self.pipeline.add_marker(marker) as u32)
    }

    pub fn add_markers(&mut self, bytes: &[u8]) -> Result<Vec<u32>, JsValue> {
        let markers =
            tracear_core::marker::load_all(bytes).map_err(|e| JsValue::from_str(&e))?;
        let mut indices = Vec::with_capacity(markers.len());
        for marker in markers {
            indices.push(self.pipeline.add_marker(marker) as u32);
        }
        Ok(indices)
    }

    pub fn marker_count(&self) -> u32 {
        self.pipeline.marker_count() as u32
    }

    /// Detect the requested marker indices in an RGBA frame.
    pub fn detect_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        attempts: &[u32],
    ) -> Result<Vec<f64>, JsValue> {
        let gray = rgba_to_gray(rgba, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(self.detect_gray(&gray, attempts))
    }

    /// RGBA variant that area-downscales to the requested output size first
    /// (used when the fast VideoFrame path is unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn detect_rgba_scaled(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        attempts: &[u32],
    ) -> Result<Vec<f64>, JsValue> {
        if out_width == 0 || out_height == 0 {
            return Err(JsValue::from_str("detect_rgba_scaled: zero output dimension"));
        }
        let gray = rgba_to_gray(rgba, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        Ok(self.detect_gray(&gray, attempts))
    }

    /// Detect the requested marker indices from a VideoFrame Y plane,
    /// area-downscaled to `out_width` x `out_height`.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_yplane(
        &self,
        y: &[u8],
        stride: u32,
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        attempts: &[u32],
    ) -> Result<Vec<f64>, JsValue> {
        if out_width == 0 || out_height == 0 {
            return Err(JsValue::from_str("detect_yplane: zero output dimension"));
        }
        let gray = gray_from_y_plane(y, stride as usize, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        Ok(self.detect_gray(&gray, attempts))
    }

    /// Phase A of a split detection frame: extract features once. Pair with
    /// `detect_end` (external/GPU matches) or `detect_end_cpu`.
    pub fn detect_begin_rgba(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        attempts: &[u32],
    ) -> Result<(), JsValue> {
        let gray = rgba_to_gray(rgba, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        self.detect_begin_gray(&gray, attempts);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn detect_begin_rgba_scaled(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        attempts: &[u32],
    ) -> Result<(), JsValue> {
        if out_width == 0 || out_height == 0 {
            return Err(JsValue::from_str("detect_begin_rgba_scaled: zero output dimension"));
        }
        let gray = rgba_to_gray(rgba, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        self.detect_begin_gray(&gray, attempts);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn detect_begin_yplane(
        &mut self,
        y: &[u8],
        stride: u32,
        width: u32,
        height: u32,
        out_width: u32,
        out_height: u32,
        attempts: &[u32],
    ) -> Result<(), JsValue> {
        if out_width == 0 || out_height == 0 {
            return Err(JsValue::from_str("detect_begin_yplane: zero output dimension"));
        }
        let gray = gray_from_y_plane(y, stride as usize, width as usize, height as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        let gray = if gray.w == out_width as usize && gray.h == out_height as usize {
            gray
        } else {
            gray.resize_area(out_width as usize, out_height as usize)
        };
        self.detect_begin_gray(&gray, attempts);
        Ok(())
    }

    fn detect_begin_gray(&mut self, gray: &GrayImage, attempts: &[u32]) {
        let attempts: Vec<usize> = attempts.iter().map(|&i| i as usize).collect();
        self.pipeline.detect_begin(gray, &attempts);
    }

    /// Drop the pending detection half-frame (external matcher failed).
    pub fn detect_cancel(&mut self) {
        self.pipeline.detect_cancel();
    }

    /// Descriptors of the pending detection frame, 8 u32 words each.
    pub fn pending_descriptors(&self) -> Vec<u32> {
        match self.pipeline.detect_pending_features() {
            Some(f) => {
                let mut out = Vec::with_capacity(f.descriptors.len() * 8);
                for d in &f.descriptors {
                    out.extend_from_slice(&descriptor_words(d));
                }
                out
            }
            None => Vec::new(),
        }
    }

    pub fn pending_attempts(&self) -> Vec<u32> {
        self.pipeline.detect_pending_attempts().iter().map(|&i| i as u32).collect()
    }

    pub fn pending_train_counts(&self) -> Vec<u32> {
        self.pipeline
            .detect_pending_attempts()
            .iter()
            .map(|&i| self.pipeline.marker(i).map(|m| m.descriptors.len() as u32).unwrap_or(0))
            .collect()
    }

    pub fn marker_descriptors(&self, index: u32) -> Vec<u32> {
        match self.pipeline.marker(index as usize) {
            Some(m) => {
                let mut out = Vec::with_capacity(m.descriptors.len() * 8);
                for d in &m.descriptors {
                    out.extend_from_slice(&descriptor_words(d));
                }
                out
            }
            None => Vec::new(),
        }
    }

    pub fn marker_positions(&self, index: u32) -> Vec<f32> {
        match self.pipeline.marker(index as usize) {
            Some(m) => {
                let mut out = Vec::with_capacity(m.positions.len() * 2);
                for &(x, y) in &m.positions {
                    out.push(x);
                    out.push(y);
                }
                out
            }
            None => Vec::new(),
        }
    }

    pub fn detector_params(&self) -> Vec<f64> {
        let c = &self.pipeline.detector_config;
        vec![c.match_max_dist as f64, c.match_ratio as f64, c.second_dist_px as f64]
    }

    /// Phase B with externally computed matches `[marker, query, train, distance]`.
    pub fn detect_end(&mut self, records: &[u32]) -> Vec<f64> {
        let (chunks, _) = records.as_chunks::<4>();
        let recs: Vec<MatchRecord> = chunks
            .iter()
            .map(|c| MatchRecord { marker: c[0], query: c[1], train: c[2], distance: c[3] })
            .collect();
        let results = self.pipeline.detect_end(&recs);
        let mut out = Vec::with_capacity(results.len() * DETECTION_STRIDE);
        encode_detections(&results, &mut out);
        out
    }

    /// Phase B with in-engine matching (CPU fallback for the split path).
    pub fn detect_end_cpu(&mut self) -> Vec<f64> {
        let results = self.pipeline.detect_end_cpu();
        let mut out = Vec::with_capacity(results.len() * DETECTION_STRIDE);
        encode_detections(&results, &mut out);
        out
    }
}

/// Compile an RGBA image into `.tracear` marker bytes.
#[wasm_bindgen]
pub fn compile_marker_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, JsValue> {
    let gray = rgba_to_gray(rgba, width as usize, height as usize).map_err(|e| JsValue::from_str(&e))?;
    Ok(compile_marker(&gray, &CompileConfig::default()).to_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_conversion_matches_luma() {
        let rgba = [255u8, 255, 255, 255, 0, 0, 0, 255];
        let g = rgba_to_gray(&rgba, 2, 1).unwrap();
        assert_eq!(g.at(0, 0), 255);
        assert_eq!(g.at(1, 0), 0);
    }

    #[test]
    fn y_plane_stride_crop() {
        // 3x2 visible in a stride-4 buffer; last row has no tail padding.
        let y = [1u8, 2, 3, 99, 4, 5, 6];
        let g = gray_from_y_plane(&y, 4, 3, 2).unwrap();
        assert_eq!(g.data, vec![1, 2, 3, 4, 5, 6]);
        assert!(gray_from_y_plane(&y, 2, 3, 2).is_err()); // stride < width
        assert!(gray_from_y_plane(&y[..5], 4, 3, 2).is_err()); // too short
    }

    #[test]
    fn focal_lock_binding() {
        let mut engine = Engine::new();
        assert!(!engine.is_focal_locked());
        engine.set_focal_ratio(0.9);
        assert!(engine.is_focal_locked());
        assert_eq!(engine.focal_ratio(), 0.9);
        // Invalid input clears the lock; the last value stays served.
        engine.set_focal_ratio(f64::NAN);
        assert!(!engine.is_focal_locked());
        assert_eq!(engine.focal_ratio(), 0.9);
        engine.set_focal_ratio(0.7);
        assert!(engine.is_focal_locked());
        engine.set_focal_ratio(0.0);
        assert!(!engine.is_focal_locked());
        assert_eq!(engine.focal_ratio(), 0.7);
    }
}

//! Runtime detection: find a compiled marker in a camera frame and return the
//! marker->frame homography.
//!
//! Frame-side work (pyramid + FAST + BRIEF) does not depend on the marker, so
//! it is factored into [`FrameFeatures`]: extract once per frame, then match
//! any number of markers against it. With multi-target sessions this is the
//! difference between O(markers) and O(1) feature extractions per frame.

use crate::brief::Descriptor;
use crate::features::{extract_features_into, FeatureScratch};
use crate::homography::{self, quad_sane};
use crate::image::{build_pyramid_into, GrayImage};
use crate::marker::CompiledMarker;
use crate::matcher;
use nalgebra::Matrix3;

pub struct DetectorConfig {
    pub fast_threshold: u8,
    pub max_features_per_level: usize,
    pub pyramid_min_side: usize,
    pub pyramid_max_levels: usize,
    pub match_max_dist: u32,
    pub match_ratio: f32,
    /// "Second best" for the ratio test must be at least this far away in
    /// marker space (see matcher docs).
    pub second_dist_px: f32,
    pub ransac_thresh_px: f64,
    pub ransac_iters: usize,
    pub min_inliers: usize,
    pub min_inlier_ratio: f32,
    pub seed: u64,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            fast_threshold: 20,
            max_features_per_level: 350,
            pyramid_min_side: 80,
            pyramid_max_levels: 4,
            match_max_dist: 64,
            match_ratio: 0.8,
            second_dist_px: 8.0,
            ransac_thresh_px: 3.0,
            ransac_iters: 500,
            min_inliers: 10,
            // False-positive rejection is carried by the absolute inlier count
            // and the quad sanity check; this ratio is only a loose bound. A
            // small marker in a feature-rich scene legitimately produces many
            // unrelated background matches, so keep this permissive.
            min_inlier_ratio: 0.12,
            seed: 42,
        }
    }
}

pub struct Detection {
    /// Maps marker level-0 px -> frame level-0 px.
    pub homography: Matrix3<f64>,
    pub inliers: usize,
    pub matches: usize,
}

/// Marker-independent per-frame detection data: keypoints and descriptors from
/// every pyramid level, positions already converted to frame level-0 px.
#[derive(Default)]
pub struct FrameFeatures {
    pub positions: Vec<(f64, f64)>,
    pub descriptors: Vec<Descriptor>,
    /// Reused f32 staging for the per-level extraction; not part of the
    /// public result contract.
    pub(crate) positions_tmp: Vec<(f32, f32)>,
}

impl FrameFeatures {
    pub fn clear(&mut self) {
        self.positions.clear();
        self.descriptors.clear();
        self.positions_tmp.clear();
    }
}

/// Extract into reusable feature/scratch buffers. Positions are scaled to
/// frame level-0 px; descriptors are appended in the same per-level order as
/// the original allocating implementation.
pub fn extract_frame_features_into(
    frame: &GrayImage,
    cfg: &DetectorConfig,
    feats: &mut FrameFeatures,
    scratch: &mut FeatureScratch,
) {
    feats.clear();
    build_pyramid_into(
        frame,
        cfg.pyramid_min_side,
        cfg.pyramid_max_levels,
        &mut scratch.levels,
    );
    let FeatureScratch { level, levels } = scratch;
    for (li, level_img) in levels.iter().enumerate() {
        let s = (1usize << li) as f32;
        extract_features_into(
            level_img,
            cfg.fast_threshold,
            cfg.max_features_per_level,
            s,
            level,
            // Temporary f32 positions are converted below; keeping the
            // conversion out of the hot per-keypoint loop is not worth an
            // extra scratch vector.
            &mut feats.positions_tmp,
            &mut feats.descriptors,
        );
    }
    // The loop above filled `positions_tmp`; convert once.
    feats.positions.clear();
    feats.positions.extend(feats.positions_tmp.iter().map(|&(x, y)| (x as f64, y as f64)));
}

pub fn extract_frame_features(frame: &GrayImage, cfg: &DetectorConfig) -> FrameFeatures {
    let mut feats = FrameFeatures::default();
    let mut scratch = FeatureScratch::default();
    extract_frame_features_into(frame, cfg, &mut feats, &mut scratch);
    feats
}

/// Match one marker against pre-extracted frame features.
pub fn detect_marker_in(
    marker: &CompiledMarker,
    feats: &FrameFeatures,
    cfg: &DetectorConfig,
) -> Option<Detection> {
    if feats.descriptors.len() < cfg.min_inliers {
        return None;
    }
    let matches = matcher::match_descriptors(
        &feats.descriptors,
        &marker.descriptors,
        &marker.positions,
        cfg.match_max_dist,
        cfg.match_ratio,
        cfg.second_dist_px,
    );
    finish_detection(marker, feats, matches, cfg)
}

/// Detection from externally computed candidate matches (e.g. a GPU matcher
/// that already applied the max-distance, ratio and spatial-veto tests).
/// Candidates are de-duplicated the same way as the CPU matcher (best query
/// per train feature), then the shared RANSAC tail runs.
pub fn detect_marker_from_candidates(
    marker: &CompiledMarker,
    feats: &FrameFeatures,
    candidates: &[matcher::Match],
    cfg: &DetectorConfig,
) -> Option<Detection> {
    let matches = matcher::dedupe(candidates, marker.descriptors.len());
    finish_detection(marker, feats, matches, cfg)
}

fn finish_detection(
    marker: &CompiledMarker,
    feats: &FrameFeatures,
    matches: Vec<matcher::Match>,
    cfg: &DetectorConfig,
) -> Option<Detection> {
    if matches.len() < cfg.min_inliers {
        return None;
    }
    let src: Vec<(f64, f64)> = matches
        .iter()
        .map(|m| {
            let p = marker.positions[m.train as usize];
            (p.0 as f64, p.1 as f64)
        })
        .collect();
    let dst: Vec<(f64, f64)> = matches.iter().map(|m| feats.positions[m.query as usize]).collect();
    let res = homography::ransac(&src, &dst, cfg.ransac_thresh_px, cfg.ransac_iters, cfg.seed)?;
    let inliers = res.inliers.len();
    if inliers < cfg.min_inliers {
        return None;
    }
    if (inliers as f32) < cfg.min_inlier_ratio * matches.len() as f32 {
        return None;
    }
    if !quad_sane(&res.h, marker.width as f64, marker.height as f64) {
        return None;
    }
    Some(Detection { homography: res.h, inliers, matches: matches.len() })
}

/// One-shot convenience: extract features and match a single marker.
pub fn detect_marker(marker: &CompiledMarker, frame: &GrayImage, cfg: &DetectorConfig) -> Option<Detection> {
    detect_marker_in(marker, &extract_frame_features(frame, cfg), cfg)
}

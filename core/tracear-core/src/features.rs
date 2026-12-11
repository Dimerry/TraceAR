//! Shared feature-extraction path used by both the marker compiler and the
//! runtime detector — the two sides must produce comparable descriptors, so
//! this is deliberately one code path.
//!
//! The per-frame path (`extract_frame_features_into`) reuses every scratch
//! buffer across levels and frames: FAST score/candidate maps, the per-cell
//! selection buckets, blur intermediates, pyramid images and the output
//! vectors. The math is unchanged; only allocations are removed.

use crate::brief::{self, Descriptor, FEATURE_BORDER};
use crate::fast;
use crate::image::GrayImage;
use crate::keypoint::{select_uniform_into, Keypoint};
use crate::orientation;

pub const SELECT_CELL_PX: usize = 16;
pub const SELECT_PER_CELL: usize = 3;

/// Reusable buffers for one pyramid level.
#[derive(Default)]
pub struct LevelScratch {
    corners: Vec<fast::FastCorner>,
    scores: Vec<u16>,
    candidates: Vec<u32>,
    kps: Vec<Keypoint>,
    selected: Vec<Keypoint>,
    buckets: Vec<Vec<Keypoint>>,
    blur_a: GrayImage,
    blur_b: GrayImage,
    blur_tmp: Vec<u16>,
    blur_acc: Vec<u32>,
}

impl LevelScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Reusable buffers for a whole frame (pyramid + one level's scratch).
#[derive(Default)]
pub struct FeatureScratch {
    pub(crate) level: LevelScratch,
    pub levels: Vec<GrayImage>,
}

impl FeatureScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// FAST -> uniform selection -> orientation + steered BRIEF on a smoothed copy.
/// Returned positions are in `img`'s own pixel space multiplied by `scale`.
/// `pos`/`desc` are appended to; callers clear them once per frame.
pub fn extract_features_into(
    img: &GrayImage,
    fast_threshold: u8,
    max_features: usize,
    scale: f32,
    scratch: &mut LevelScratch,
    pos: &mut Vec<(f32, f32)>,
    desc: &mut Vec<Descriptor>,
) {
    fast::detect_into(
        img,
        fast_threshold,
        FEATURE_BORDER,
        &mut scratch.scores,
        &mut scratch.candidates,
        &mut scratch.corners,
    );
    scratch.kps.clear();
    for c in &scratch.corners {
        scratch.kps.push(Keypoint {
            x: c.x as f32,
            y: c.y as f32,
            score: c.score,
            angle: 0.0,
            level: 0,
        });
    }
    select_uniform_into(
        &mut scratch.kps,
        img.w,
        img.h,
        SELECT_CELL_PX,
        SELECT_PER_CELL,
        max_features,
        &mut scratch.buckets,
        &mut scratch.selected,
    );
    // ~= Gaussian sigma 2; used for both orientation and descriptor sampling.
    img.box_blur_into(2, &mut scratch.blur_a, &mut scratch.blur_tmp, &mut scratch.blur_acc);
    scratch
        .blur_a
        .box_blur_into(2, &mut scratch.blur_b, &mut scratch.blur_tmp, &mut scratch.blur_acc);
    for kp in &scratch.selected {
        let angle = orientation::compute(&scratch.blur_b, kp.x, kp.y);
        desc.push(brief::compute(&scratch.blur_b, kp.x, kp.y, angle));
        pos.push((kp.x * scale, kp.y * scale));
    }
}

/// Allocation-owning convenience wrapper (marker compiler / tests).
pub fn extract_features(
    img: &GrayImage,
    fast_threshold: u8,
    max_features: usize,
) -> (Vec<(f32, f32)>, Vec<Descriptor>) {
    let mut scratch = LevelScratch::new();
    let mut pos = Vec::new();
    let mut desc = Vec::new();
    extract_features_into(img, fast_threshold, max_features, 1.0, &mut scratch, &mut pos, &mut desc);
    (pos, desc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    #[test]
    fn extracts_features_from_textured_image() {
        let img = synthetic::textured_image(256, 256, 21);
        let (pos, desc) = extract_features(&img, 20, 500);
        assert_eq!(pos.len(), desc.len());
        assert!(pos.len() > 50, "only {} features", pos.len());
        for &(x, y) in &pos {
            assert!(x >= FEATURE_BORDER as f32 && x < (256 - FEATURE_BORDER) as f32);
            assert!(y >= FEATURE_BORDER as f32 && y < (256 - FEATURE_BORDER) as f32);
        }
    }
}

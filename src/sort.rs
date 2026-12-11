//! Back-to-front ordering of the splats for a view, on a background thread: a 16-bit
//! counting sort of depth, fast enough (a few ms for a million splats) to keep up with
//! the camera. The renderer draws with the latest order it has.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::Arc;

use glam::Vec3;
use rayon::prelude::*;

pub struct Sorter {
    request: Sender<(Vec3, Vec3)>,
    result: Receiver<Vec<u32>>,
}

impl Sorter {
    pub fn new(positions: Arc<Vec<[f32; 3]>>) -> Sorter {
        let (request, requests) = channel::<(Vec3, Vec3)>();
        let (results, result) = channel();
        std::thread::Builder::new()
            .name("splat-sort".into())
            .spawn(move || {
                while let Ok(mut req) = requests.recv() {
                    // Only the latest view matters.
                    while let Ok(r) = requests.try_recv() {
                        req = r;
                    }
                    let order = sort(&positions, req.0, req.1);
                    if results.send(order).is_err() {
                        break;
                    }
                }
            })
            .expect("spawning sort thread");
        Sorter { request, result }
    }

    pub fn request(&self, eye: Vec3, forward: Vec3) {
        let _ = self.request.send((eye, forward));
    }

    /// The newest finished order, if any.
    pub fn latest(&self) -> Option<Vec<u32>> {
        let mut last = None;
        while let Ok(o) = self.result.try_recv() {
            last = Some(o);
        }
        last
    }
}

/// Indices of `positions` from far to near along `forward`.
pub fn sort(positions: &[[f32; 3]], eye: Vec3, forward: Vec3) -> Vec<u32> {
    let depth: Vec<f32> = positions.par_iter().map(|p| (Vec3::from(*p) - eye).dot(forward)).collect();
    let (mut lo, mut hi) = depth.par_iter().fold(|| (f32::MAX, f32::MIN), |(a, b), &d| (a.min(d), b.max(d))).reduce(
        || (f32::MAX, f32::MIN),
        |(a, b), (c, d)| (a.min(c), b.max(d)),
    );
    if !(hi > lo) {
        lo = 0.0;
        hi = 1.0;
    }
    const BUCKETS: usize = 65536;
    let scale = (BUCKETS - 1) as f32 / (hi - lo);
    // Far first: bucket 0 is the farthest.
    let keys: Vec<u16> = depth.par_iter().map(|d| ((hi - d) * scale) as u16).collect();
    let mut counts = vec![0u32; BUCKETS];
    for &k in &keys {
        counts[k as usize] += 1;
    }
    let mut start = 0u32;
    for c in counts.iter_mut() {
        let n = *c;
        *c = start;
        start += n;
    }
    let mut order = vec![0u32; keys.len()];
    for (i, &k) in keys.iter().enumerate() {
        let slot = &mut counts[k as usize];
        order[*slot as usize] = i as u32;
        *slot += 1;
    }
    order
}

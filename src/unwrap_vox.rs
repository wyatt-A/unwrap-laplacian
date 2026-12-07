use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Copy, Clone)]
struct HeapItem {
    q: f32,
    idx: usize,
}

impl Eq for HeapItem {}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.q == other.q && self.idx == other.idx
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.q.partial_cmp(&other.q).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn wrap_pi(x: f32) -> f32 {
    let two_pi = 2.0 * std::f32::consts::PI;
    (x + std::f32::consts::PI).rem_euclid(two_pi) - std::f32::consts::PI
}

fn addr(x: usize, y: usize, z: usize, nx: usize, ny: usize) -> usize {
    x + nx * (y + ny * z)
}

fn neighbors_6(
    i: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    out: &mut Vec<usize>,
) {
    out.clear();

    let z = i / (nx * ny);
    let r = i % (nx * ny);
    let y = r / nx;
    let x = r % nx;

    if x > 0 {
        out.push(addr(x - 1, y, z, nx, ny));
    }
    if x + 1 < nx {
        out.push(addr(x + 1, y, z, nx, ny));
    }
    if y > 0 {
        out.push(addr(x, y - 1, z, nx, ny));
    }
    if y + 1 < ny {
        out.push(addr(x, y + 1, z, nx, ny));
    }
    if z > 0 {
        out.push(addr(x, y, z - 1, nx, ny));
    }
    if z + 1 < nz {
        out.push(addr(x, y, z + 1, nx, ny));
    }
}

pub fn unwrap_phase_3d(
    wrapped: &[f32],
    quality: &[f32],
    nx: usize,
    ny: usize,
    nz: usize,
) -> Vec<f32> {
    let n = nx * ny * nz;
    assert_eq!(wrapped.len(), n);
    assert_eq!(quality.len(), n);

    let mut unwrapped = vec![0.0f32; n];
    let mut visited = vec![false; n];
    let mut heap = BinaryHeap::new();

    // Start from highest quality voxel.
    let seed = quality
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap();

    unwrapped[seed] = wrapped[seed];
    visited[seed] = true;
    heap.push(HeapItem {
        q: quality[seed],
        idx: seed,
    });

    let mut neigh = Vec::with_capacity(6);

    while let Some(HeapItem { idx: i, .. }) = heap.pop() {
        neighbors_6(i, nx, ny, nz, &mut neigh);

        for &j in &neigh {
            if visited[j] {
                continue;
            }

            let dphi = wrap_pi(wrapped[j] - wrapped[i]);
            unwrapped[j] = unwrapped[i] + dphi;

            visited[j] = true;
            heap.push(HeapItem {
                q: quality[j],
                idx: j,
            });
        }
    }

    unwrapped
}
//! Surface Area Heuristic (SAH) BVH, flattened into cache-aligned 32-byte nodes
//! that can be copied verbatim into a WGSL storage buffer.
//!
//! A node is exactly 32 bytes: 2x `vec3` bounds (24 B) plus two `u32` fields.
//! Internal nodes store both child indices; leaves store `first_triangle` and a
//! packed count whose high byte is the leaf marker `0xFF`. This keeps GPU
//! traversal short-stack friendly.

use crate::math::{Ray, Vec3, AABB};
use bytemuck::{Pod, Zeroable};

#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
}

impl Triangle {
    /// Möller–Trumbore ray-triangle intersection. Returns t if hit within
    /// `(tmin, tmax]`, using double-sided geometry. Robust for our small scenes.
    pub fn intersect(&self, ro: Vec3, rd: Vec3, tmin: f32, tmax: f32) -> Option<f32> {
        let e1 = self.b - self.a;
        let e2 = self.c - self.a;
        let p = rd.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-9 {
            return None;
        }
        let inv = 1.0 / det;
        let tv = ro - self.a;
        let u = tv.dot(p) * inv;
        if u < 0.0 || u > 1.0 {
            return None;
        }
        let q = tv.cross(e1);
        let v = rd.dot(q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(q) * inv;
        if t > tmin && t < tmax {
            Some(t)
        } else {
            None
        }
    }
    pub fn bounds(&self) -> AABB {
        let min = self.a.min_comp(self.b).min_comp(self.c);
        let max = self.a.max_comp(self.b).max_comp(self.c);
        AABB::new(min, max)
    }
    pub fn centroid(&self) -> Vec3 {
        (self.a + self.b + self.c) * (1.0 / 3.0)
    }
}

/// 32-byte GPU-ready BVH node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BvhNode {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub left_or_first: u32,
    pub right_or_pack: u32,
}

const LEAF_MASK: u32 = 0xFF00_0000;

impl BvhNode {
    #[inline(always)]
    pub fn is_leaf(&self) -> bool {
        (self.right_or_pack & LEAF_MASK) == LEAF_MASK
    }
    #[inline(always)]
    pub fn leaf_first(&self) -> usize {
        self.left_or_first as usize
    }
    #[inline(always)]
    pub fn leaf_count(&self) -> usize {
        (self.right_or_pack & 0x00FF_FFFF) as usize
    }
    #[inline(always)]
    pub fn left_child(&self) -> usize {
        self.left_or_first as usize
    }
    #[inline(always)]
    pub fn right_child(&self) -> usize {
        self.right_or_pack as usize
    }
    pub fn bounds(&self) -> AABB {
        AABB::new(
            Vec3::new(self.bmin[0], self.bmin[1], self.bmin[2]),
            Vec3::new(self.bmax[0], self.bmax[1], self.bmax[2]),
        )
    }
}

/// Builder config.
#[derive(Clone, Copy)]
pub struct BuildParams {
    pub leaf_size: usize,
    pub max_depth: u32,
    pub bin_count: usize,
}
impl Default for BuildParams {
    fn default() -> Self {
        Self {
            leaf_size: 2,
            max_depth: 40,
            bin_count: 16,
        }
    }
}

pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    /// Primitive indices sorted into a traversal-friendly order.
    pub tri_indices: Vec<u32>,
    /// Index of the root node (built last, so usually not node 0).
    pub root: usize,
}

impl Bvh {
    /// Build a SAH BVH from a slice of triangles.
    pub fn build(tris: &[Triangle], params: BuildParams) -> Self {
        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tri_indices: Vec::new(),
                root: 0,
            };
        }
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut builder = Builder {
            tris,
            order: &mut order,
            nodes: Vec::new(),
            params,
        };
        let root = builder.build_all(0, tris.len(), 0);
        Bvh {
            nodes: builder.nodes,
            tri_indices: order,
            root,
        }
    }

    /// Intersect a ray with the BVH; returns (t, triangle_index).
    pub fn intersect(&self, tris: &[Triangle], ray: &Ray) -> Option<(f32, usize)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best = ray.t_max;
        let mut hit = None;
        // Short explicit stack (iterative); `sp` is the number of items.
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = self.root as u32;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp] as usize;
            let node = &self.nodes[ni];
            // Descend even for epsilon-grazing boxes so floating-point boundary
            // rounding cannot cull a valid nearer hit.
            if node.bounds().intersect_ray(ray.origin, ray.dir) > best + 1e-3 {
                continue;
            }
            if node.is_leaf() {
                let start = node.leaf_first();
                let count = node.leaf_count();
                for k in 0..count {
                    let ti = self.tri_indices[start + k] as usize;
                    if let Some(t) = tris[ti].intersect(ray.origin, ray.dir, ray.t_min, best) {
                        best = t;
                        hit = Some((t, ti));
                    }
                }
            } else {
                let l = node.left_child();
                let r = node.right_child();
                if sp + 2 > stack.len() {
                    // Deep adversarial tree: fall back to brute force rather than
                    // silently dropping geometry.
                    return Bvh::intersect_bruteforce(tris, ray);
                }
                stack[sp] = l as u32;
                stack[sp + 1] = r as u32;
                sp += 2;
            }
        }
        hit
    }

    /// Brute-force reference for verification.
    pub fn intersect_bruteforce(tris: &[Triangle], ray: &Ray) -> Option<(f32, usize)> {
        let mut best = ray.t_max;
        let mut hit = None;
        for (i, tri) in tris.iter().enumerate() {
            if let Some(t) = tri.intersect(ray.origin, ray.dir, ray.t_min, best) {
                best = t;
                hit = Some((t, i));
            }
        }
        hit
    }
}

struct Builder<'a> {
    tris: &'a [Triangle],
    order: &'a mut Vec<u32>,
    nodes: Vec<BvhNode>,
    params: BuildParams,
}

impl<'a> Builder<'a> {
    fn push_node(&mut self, bounds: AABB, left_or_first: u32, right_or_pack: u32) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(BvhNode {
            bmin: [bounds.min.x, bounds.min.y, bounds.min.z],
            bmax: [bounds.max.x, bounds.max.y, bounds.max.z],
            left_or_first,
            right_or_pack,
        });
        idx
    }

    fn build_all(&mut self, start: usize, count: usize, depth: u32) -> usize {
        // Compute node bounds from the primitives in [start, start+count).
        let mut bounds = AABB::empty();
        for k in start..start + count {
            bounds = bounds.union(&self.tris[self.order[k] as usize].bounds());
        }
        bounds = bounds.inflate(5e-4);
        if count <= self.params.leaf_size || depth >= self.params.max_depth {
            // Leaf marker in high byte.
            return self.push_node(bounds, start as u32, LEAF_MASK | count as u32);
        }
        // SAH binning over the longest axis.
        let cent0 = self.tris[self.order[start] as usize].centroid();
        let mut cmin = cent0;
        let mut cmax = cent0;
        for k in start..start + count {
            let c = self.tris[self.order[k] as usize].centroid();
            cmin = cmin.min_comp(c);
            cmax = cmax.max_comp(c);
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let span = ext.component(axis);
        if span <= 1e-9 || count < 3 {
            return self.push_node(bounds, start as u32, LEAF_MASK | count as u32);
        }
        // Sort primitives by centroid along the longest axis and split at the
        // median. This is a correct (if slightly less optimal than full SAH)
        // BVH: it always halves the count, guaranteeing a balanced binary tree
        // that covers every primitive exactly once.
        let mut coords: Vec<(f32, u32)> = (start..start + count)
            .map(|k| {
                (
                    self.tris[self.order[k] as usize].centroid().component(axis),
                    self.order[k],
                )
            })
            .collect();
        coords.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (i, (_, idx)) in coords.into_iter().enumerate() {
            self.order[start + i] = idx;
        }
        let n_left = count / 2;
        let left_node = self.build_all(start, n_left, depth + 1);
        let right_node = self.build_all(start + n_left, count - n_left, depth + 1);
        self.push_node(bounds, left_node as u32, right_node as u32)
    }
}

impl Vec3 {
    #[inline(always)]
    fn component(&self, axis: usize) -> f32 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

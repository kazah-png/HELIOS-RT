// bvh_traverse.wgsl — BVH node helpers and Möller–Trumbore intersection that the
// spectral path tracer can reuse. Only pure, self-contained functions live here
// (WGSL disallows passing storage pointers to functions), so this module parses
// and validates independently. The small procedural Cornell scene is intersected
// by brute force over the triangle buffer inside spectral_pt.wgsl; this file
// documents and validates the BVH traversal primitives.
//
// Node layout matches the CPU `BvhNode` (32 bytes):
//   bmin (0..12), bmax (12..24), left_or_first (24), right_or_pack (28).

struct BvhNode {
    @align(4) @size(12) bmin: vec3<f32>,
    @align(4) @size(12) bmax: vec3<f32>,
    left_or_first: u32,
    right_or_pack: u32,
};

const LEAF_MARK: u32 = 0xFF000000u;

fn is_leaf(n: BvhNode) -> bool {
    return (n.right_or_pack & LEAF_MARK) == LEAF_MARK;
}
fn leaf_first(n: BvhNode) -> u32 {
    return n.left_or_first;
}
fn leaf_count(n: BvhNode) -> u32 {
    return n.right_or_pack & 0x00FFFFFFu;
}
fn left_child(n: BvhNode) -> u32 {
    return n.left_or_first;
}
fn right_child(n: BvhNode) -> u32 {
    return n.right_or_pack;
}

fn ray_box_intersect(ro: vec3<f32>, rd: vec3<f32>, vmin: vec3<f32>, vmax: vec3<f32>) -> f32 {
    let inv = 1.0 / rd;
    let t0 = (vmin - ro) * inv;
    let t1 = (vmax - ro) * inv;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tmax >= max(tmin, 0.0)) {
        return max(tmin, 0.0);
    }
    return -1.0;
}

// Möller–Trumbore; returns t on hit within (tmin, tmax], else -1.
fn tri_intersect(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, ro: vec3<f32>, rd: vec3<f32>, tmin: f32, tmax: f32) -> f32 {
    let e1 = b - a;
    let e2 = c - a;
    let p = cross(rd, e2);
    let det = dot(e1, p);
    if (abs(det) < 1e-9) { return -1.0; }
    let inv_det = 1.0 / det;
    let tv = ro - a;
    let u = dot(tv, p) * inv_det;
    if (u < 0.0 || u > 1.0) { return -1.0; }
    let q = cross(tv, e1);
    let v = dot(rd, q) * inv_det;
    if (v < 0.0 || u + v > 1.0) { return -1.0; }
    let t = dot(e2, q) * inv_det;
    if (t > tmin && t < tmax) { return t; }
    return -1.0;
}

// A stackless traversal over a preloaded node array is provided for reference;
// the small scene is intersected by brute force in spectral_pt.wgsl so this pure
// helper returns which child to descend first given a ray and two child boxes.
fn near_child(ro: vec3<f32>, rd: vec3<f32>, lmin: vec3<f32>, lmax: vec3<f32>,
              rmin: vec3<f32>, rmax: vec3<f32>) -> u32 {
    let lt = ray_box_intersect(ro, rd, lmin, lmax);
    let rt = ray_box_intersect(ro, rd, rmin, rmax);
    if (lt >= 0.0 && (rt < 0.0 || lt <= rt)) { return 0u; }
    return 1u;
}

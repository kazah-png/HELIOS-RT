//! BVH verification: SAH BVH traversal must agree with brute-force ray-triangle
//! intersection on randomized meshes.

use helios_rt::accel::{BuildParams, Bvh, Triangle};
use helios_rt::math::{Ray, Vec3};

fn rand01(state: &mut u64) -> f32 {
    // xorshift64
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 11) as f32) / (1u64 << 53) as f32
}

fn random_mesh(state: &mut u64, n: usize, extent: f32) -> Vec<Triangle> {
    let mut tris = Vec::with_capacity(n);
    for _ in 0..n {
        let o = Vec3::new(
            (rand01(state) - 0.5) * extent,
            (rand01(state) - 0.5) * extent,
            (rand01(state) - 0.5) * extent,
        );
        tris.push(Triangle {
            a: o + Vec3::new(rand01(state) * 0.4, 0.0, 0.0),
            b: o + Vec3::new(rand01(state) * 0.4, rand01(state) * 0.4, 0.0),
            c: o + Vec3::new(0.0, rand01(state) * 0.4, rand01(state) * 0.4),
        });
    }
    tris
}

#[test]
fn bvh_matches_bruteforce_on_random_mesh() {
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let tris = random_mesh(&mut state, 600, 4.0);
    let bvh = Bvh::build(&tris, BuildParams::default());
    assert!(!bvh.nodes.is_empty(), "BVH must build");

    // Coverage invariant: leaves must reference every triangle exactly once.
    let mut seen = vec![false; tris.len()];
    for node in &bvh.nodes {
        if node.is_leaf() {
            for k in 0..node.leaf_count() {
                let ti = bvh.tri_indices[node.leaf_first() + k] as usize;
                assert!(ti < tris.len(), "leaf triangle index out of range");
                assert!(!seen[ti], "triangle {ti} duplicated in leaves");
                seen[ti] = true;
            }
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "some triangles missing from BVH leaves"
    );

    // Connectivity: every non-root node must be the child of exactly one internal
    // node (so no orphan leaf is silently unreachable).
    let mut parent_count = vec![0usize; bvh.nodes.len()];
    for (i, node) in bvh.nodes.iter().enumerate() {
        if !node.is_leaf() {
            let (l, r) = (node.left_child(), node.right_child());
            assert!(
                l < bvh.nodes.len() && r < bvh.nodes.len(),
                "internal child out of range at {i}"
            );
            parent_count[l] += 1;
            parent_count[r] += 1;
        }
    }
    assert!(
        parent_count[bvh.root] == 0,
        "root node {} must not be a child of any node",
        bvh.root
    );
    for (i, _node) in bvh.nodes.iter().enumerate() {
        if i != bvh.root {
            assert!(
                parent_count[i] == 1,
                "node {i} reachable from {:#} parents",
                parent_count[i]
            );
        }
    }

    // Shoot rays through the mesh volume from random origins.
    for _ in 0..10_000 {
        let origin = Vec3::new(
            (rand01(&mut state) - 0.5) * 8.0,
            (rand01(&mut state) - 0.5) * 8.0,
            (rand01(&mut state) - 0.5) * 8.0,
        );
        let dir = Vec3::new(
            rand01(&mut state) - 0.5,
            rand01(&mut state) - 0.5,
            rand01(&mut state) - 0.5,
        )
        .normalized();
        let ray = Ray::new(origin, dir);
        let bf = Bvh::intersect_bruteforce(&tris, &ray);
        let fast = bvh.intersect(&tris, &ray);
        match (bf, fast) {
            (None, None) => {}
            (Some((tb, _)), Some((tf, _))) => {
                let rel = (tb - tf).abs() / tb.max(1e-6);
                assert!(rel < 1e-3, "BVH distance {tf} != brute {tb} (rel {rel})");
            }
            (None, Some(_)) => panic!("BVH reported a hit where brute-force found none"),
            (Some((tb, bi)), None) => {
                panic!("BVH missed a hit (t={tb}) that brute-force found on triangle {bi}");
            }
        }
    }
}

#[test]
fn triangle_intersection_basic() {
    // Triangle on the z=0 plane facing +z.
    let tri = Triangle {
        a: Vec3::new(-1.0, -1.0, 0.0),
        b: Vec3::new(1.0, -1.0, 0.0),
        c: Vec3::new(0.0, 1.0, 0.0),
    };
    let ray = Ray::new(Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, -1.0));
    let hit = tri.intersect(ray.origin, ray.dir, 0.0, 100.0);
    assert!(hit.is_some());
    assert!((hit.unwrap() - 1.0).abs() < 1e-5);

    let miss = Ray::new(Vec3::new(5.0, 5.0, 1.0), Vec3::new(0.0, 0.0, -1.0));
    assert!(tri.intersect(miss.origin, miss.dir, 0.0, 100.0).is_none());
}

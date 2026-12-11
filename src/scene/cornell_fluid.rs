//! Procedural scene: a Cornell box with a dispersive glass prism and a volumetric
//! fluid (smoke/fire) domain coupled into the path tracer.
//!
//! Returns geometry (triangles + per-triangle material index), the material
//! table, and the bounding box of the fluid volume used for Woodcock tracking.

use crate::accel::Triangle;
use crate::math::{Vec3, AABB};
use crate::scene::material::Material;

/// Small helper that owns the two interleaved geometry buffers.
struct B {
    tris: Vec<Triangle>,
    mats: Vec<u32>,
}
impl B {
    fn new() -> Self {
        B {
            tris: Vec::new(),
            mats: Vec::new(),
        }
    }
    fn tri(&mut self, a: Vec3, b: Vec3, c: Vec3, m: usize) {
        self.tris.push(Triangle { a, b, c });
        self.mats.push(m as u32);
    }
    /// Two triangles forming a quad (a,b) -> (c,d).
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, m: usize) {
        self.tri(a, b, c, m);
        self.tri(a, c, d, m);
    }
}

pub struct Scene {
    pub triangles: Vec<Triangle>,
    pub tri_material: Vec<u32>,
    pub materials: Vec<Material>,
    /// Bounding box of the fluid (smoke/fire) domain in world space.
    pub fluid_domain: AABB,
}

impl Scene {
    pub fn cornell_fluid() -> Self {
        let mut b = B::new();

        let white = Material::diffuse(0.75, 0.75, 0.75);
        let red = Material::diffuse(0.63, 0.065, 0.05);
        let green = Material::diffuse(0.14, 0.45, 0.09);
        let light = Material::emitter(40.0, 40.0, 40.0, 5600.0);
        let prism = Material::cauchy_glass(1.50, 2.0e3, 1.0);
        let floor_col = Material::diffuse(0.60, 0.58, 0.55);

        const IW: usize = 0;
        const IR: usize = 2;
        const IG: usize = 3;
        const IL: usize = 4;
        const IP: usize = 5;
        const IB: usize = 6;

        let mut materials: Vec<Material> = vec![white; 7];
        materials[IW] = white;
        materials[IR] = red;
        materials[IG] = green;
        materials[IL] = light;
        materials[IP] = prism;
        materials[IB] = floor_col;

        // Floor quad.
        b.quad(
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            IB,
        );
        // Ceiling quad.
        b.quad(
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            IW,
        );
        // Back wall (z = -1).
        b.quad(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            IW,
        );
        // Red left wall (x = -1).
        b.quad(
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(-1.0, 1.0, 1.0),
            IR,
        );
        // Green right wall (x = +1).
        b.quad(
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, -1.0),
            IG,
        );

        // Ceiling area light.
        b.quad(
            Vec3::new(0.2, 0.999, -0.2),
            Vec3::new(-0.2, 0.999, -0.2),
            Vec3::new(-0.2, 0.999, 0.2),
            Vec3::new(0.2, 0.999, 0.2),
            IL,
        );

        // Dispersive glass prism (triangular) on the floor.
        let p1 = Vec3::new(-0.45, -0.7, -0.55);
        let p2 = Vec3::new(0.10, -0.7, -0.55);
        let p3 = Vec3::new(-0.18, 0.15, -0.55);
        let q1 = Vec3::new(-0.45, -0.7, -0.05);
        let q2 = Vec3::new(0.10, -0.7, -0.05);
        let q3 = Vec3::new(-0.18, 0.15, -0.05);
        b.tri(p1, p2, p3, IP);
        b.tri(q1, q3, q2, IP);
        b.quad(p1, p2, q2, q1, IP); // bottom
        b.quad(p2, p3, q3, q2, IP); // slope
        b.quad(p3, p1, q1, q3, IP); // slope

        // Fluid (smoke/fire) domain bounding box — centred in the air so the
        // flame floats visibly with space in front, behind and above it.
        let fluid_domain = AABB::new(Vec3::new(-0.45, -0.35, -0.45), Vec3::new(0.35, 0.65, 0.35));

        Scene {
            triangles: b.tris,
            tri_material: b.mats,
            materials,
            fluid_domain,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }
}

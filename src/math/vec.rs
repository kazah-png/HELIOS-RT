//! SIMD-friendly 3D linear algebra for HELIOS-RT.
//!
//! Types are plain `#[repr(C)]` structs so they can be passed to WGSL storage
//! buffers with `bytemuck` and padded/derived layout trivially. All types use
//! column-major 4x4 matrices and are `Copy` for fast scalar code.

#![allow(dead_code)]

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    #[inline(always)]
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
    #[inline(always)]
    pub const fn one() -> Self {
        Self::new(1.0, 1.0, 1.0)
    }
    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Self::new(v, v, v)
    }
    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline(always)]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline(always)]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline(always)]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }
    #[inline(always)]
    pub fn normalized(self) -> Self {
        let l = self.length();
        if l <= 1e-12 {
            Self::zero()
        } else {
            self * (1.0 / l)
        }
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }
    #[inline(always)]
    pub fn min_comp(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    #[inline(always)]
    pub fn max_comp(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    #[inline(always)]
    pub fn max_component(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }
    #[inline(always)]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
    /// Fast orthonormal basis (Duff et al. 2017): builds a stable tangent frame.
    #[inline(always)]
    pub fn orthonormal_basis(self) -> (Self, Self) {
        let n = self.normalized();
        let up = if n.y.abs() < 0.999 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let t = up.cross(n).normalized();
        let b = n.cross(t);
        (t, b)
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl std::ops::Sub for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl std::ops::Mul<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}
impl std::ops::Mul for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self::new(self.x * o.x, self.y * o.y, self.z * o.z)
    }
}
impl std::ops::AddAssign for Vec3 {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl std::ops::Div<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn div(self, s: f32) -> Self {
        self * (1.0 / s)
    }
}
impl std::ops::Neg for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}
impl Vec4 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }
    pub fn from_vec3(v: Vec3, w: f32) -> Self {
        Self::new(v.x, v.y, v.z, w)
    }
}
impl std::ops::Index<usize> for Vec4 {
    type Output = f32;
    #[inline(always)]
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => &self.w,
        }
    }
}
impl std::ops::IndexMut<usize> for Vec4 {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        match i {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => &mut self.w,
        }
    }
}
impl From<Vec3> for Vec4 {
    fn from(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z, 0.0)
    }
}

/// Column-major 4x4 matrix (RGBA-style memory, matches WGSL `mat4x4<f32>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Mat4 {
    pub cols: [Vec4; 4],
}

impl Mat4 {
    #[inline(always)]
    pub const fn identity() -> Self {
        Self {
            cols: [
                Vec4::new(1.0, 0.0, 0.0, 0.0),
                Vec4::new(0.0, 1.0, 0.0, 0.0),
                Vec4::new(0.0, 0.0, 1.0, 0.0),
                Vec4::new(0.0, 0.0, 0.0, 1.0),
            ],
        }
    }
    #[inline(always)]
    pub fn translation(t: Vec3) -> Self {
        let mut m = Self::identity();
        m.cols[3] = Vec4::new(t.x, t.y, t.z, 1.0);
        m
    }
    #[inline(always)]
    pub fn scaling(s: Vec3) -> Self {
        let mut m = Self::identity();
        m.cols[0] = Vec4::new(s.x, 0.0, 0.0, 0.0);
        m.cols[1] = Vec4::new(0.0, s.y, 0.0, 0.0);
        m.cols[2] = Vec4::new(0.0, 0.0, s.z, 0.0);
        m
    }
    #[inline(always)]
    pub fn multiply_mat(&self, other: &Mat4) -> Mat4 {
        let mut r = Mat4::identity();
        for c in 0..4 {
            for rw in 0..4 {
                let mut acc = 0.0f32;
                for k in 0..4 {
                    acc += other.cols[c][k] * self.cols[k][rw];
                }
                r.cols[c][rw] = acc;
            }
        }
        r
    }
    #[inline(always)]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let v = Vec4::new(p.x, p.y, p.z, 1.0);
        let x = self.cols[0].x * v.x
            + self.cols[1].x * v.y
            + self.cols[2].x * v.z
            + self.cols[3].x * v.w;
        let y = self.cols[0].y * v.x
            + self.cols[1].y * v.y
            + self.cols[2].y * v.z
            + self.cols[3].y * v.w;
        let z = self.cols[0].z * v.x
            + self.cols[1].z * v.y
            + self.cols[2].z * v.z
            + self.cols[3].z * v.w;
        Vec3::new(x, y, z)
    }
    #[inline(always)]
    pub fn transform_dir(&self, d: Vec3) -> Vec3 {
        let v = Vec4::new(d.x, d.y, d.z, 0.0);
        let x = self.cols[0].x * v.x + self.cols[1].x * v.y + self.cols[2].x * v.z;
        let y = self.cols[0].y * v.x + self.cols[1].y * v.y + self.cols[2].y * v.z;
        let z = self.cols[0].z * v.x + self.cols[1].z * v.y + self.cols[2].z * v.z;
        Vec3::new(x, y, z)
    }
    /// Right-handed perspective projection, y-up, looking down -Z (OpenGL-like).
    #[inline(always)]
    pub fn perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let nf = 1.0 / (near - far);
        Self {
            cols: [
                Vec4::new(f / aspect, 0.0, 0.0, 0.0),
                Vec4::new(0.0, f, 0.0, 0.0),
                Vec4::new(0.0, 0.0, (far + near) * nf, -1.0),
                Vec4::new(0.0, 0.0, 2.0 * far * near * nf, 0.0),
            ],
        }
    }
    #[inline(always)]
    pub fn look_at(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = (center - eye).normalized();
        let s = f.cross(up).normalized();
        let u = s.cross(f);
        Self {
            cols: [
                Vec4::new(s.x, u.x, -f.x, 0.0),
                Vec4::new(s.y, u.y, -f.y, 0.0),
                Vec4::new(s.z, u.z, -f.z, 0.0),
                Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
            ],
        }
    }
}

/// An axis-aligned bounding box.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct AABB {
    pub min: Vec3,
    pub max: Vec3,
}

impl AABB {
    #[inline(always)]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }
    #[inline(always)]
    pub fn empty() -> Self {
        Self::new(
            Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
            Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
        )
    }
    #[inline(always)]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    #[inline(always)]
    pub fn extent(&self) -> Vec3 {
        self.max - self.min
    }
    #[inline(always)]
    pub fn surface_area(&self) -> f32 {
        let e = self.extent();
        2.0 * (e.x * e.y + e.x * e.z + e.y * e.z)
    }
    #[inline(always)]
    pub fn union(&self, o: &AABB) -> AABB {
        AABB::new(
            Vec3::new(
                self.min.x.min(o.min.x),
                self.min.y.min(o.min.y),
                self.min.z.min(o.min.z),
            ),
            Vec3::new(
                self.max.x.max(o.max.x),
                self.max.y.max(o.max.y),
                self.max.z.max(o.max.z),
            ),
        )
    }
    #[inline(always)]
    pub fn inflate(&self, eps: f32) -> AABB {
        AABB::new(self.min - Vec3::splat(eps), self.max + Vec3::splat(eps))
    }
    /// Slab-method ray-box test (Tavian Barnes / Williams); returns (t_min) or inf.
    #[inline(always)]
    pub fn intersect_ray(&self, ro: Vec3, rd: Vec3) -> f32 {
        let inv = Vec3::new(1.0 / rd.x, 1.0 / rd.y, 1.0 / rd.z);
        let t0 = (self.min - ro) * inv;
        let t1 = (self.max - ro) * inv;
        let tmin = t0.min_comp(t1).max_component_ref();
        let tmax = t0.max_comp(t1).min_component_ref();
        if tmax >= tmin.max(0.0) {
            tmin.max(0.0)
        } else {
            f32::INFINITY
        }
    }
}

// Component-wise reduction helpers used by the slab test.
trait MinMaxRef {
    fn max_component_ref(&self) -> f32;
    fn min_component_ref(&self) -> f32;
}
impl MinMaxRef for Vec3 {
    #[inline(always)]
    fn max_component_ref(&self) -> f32 {
        let m0 = self.x.max(self.y);
        m0.max(self.z)
    }
    #[inline(always)]
    fn min_component_ref(&self) -> f32 {
        let m0 = self.x.min(self.y);
        m0.min(self.z)
    }
}

/// A parametric ray.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
    pub t_min: f32,
    pub t_max: f32,
}

impl Ray {
    #[inline(always)]
    pub const fn new(origin: Vec3, dir: Vec3) -> Self {
        Self {
            origin,
            dir,
            t_min: 0.0,
            t_max: f32::INFINITY,
        }
    }
    #[inline(always)]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

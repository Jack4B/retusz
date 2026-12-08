//! Retusz 1.0 GPU real-time compute engine via `wgpu` (DirectX 12 on Windows, Vulkan/GL on Linux)
//! with dual 33^3 tetrahedral LUTs (`lut_bg` + `lut_sk`), bilinear quarter-res skin mask & 3-channel
//! spatial gain, persistent `GpuPhotoSession` (zero buffer reallocations during interactive slider drags),
//! and a parallel `rayon` CPU fallback matching the WGSL shader to `<= 1/255`.
//! Author: Jack4B.

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use retusz_core::color::Lut3D;
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub const SHADER_MAIN_WGSL: &str = include_str!("shaders/render_main.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    width: u32,
    height: u32,
    lut_n: u32,
    show_clip: u32,
    show_mask: u32,
    mask_w: u32,
    mask_h: u32,
    gain_w: u32,
    gain_h: u32,
    vignette: f32,
    _pad0: f32,
    _pad1: f32,
}

/// Interactive per-frame display flags for the GPU/CPU studio shader.
#[derive(Debug, Clone, Copy, Default)]
pub struct StudioFrameOpts {
    pub vignette: f32,
    pub show_clip: bool,
    pub show_mask: bool,
}

pub struct GpuRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: Arc<wgpu::ComputePipeline>,
    bgl: wgpu::BindGroupLayout,
    pub adapter_name: String,
}

/// Persistent GPU photo session: uploads the source image once on photo load so dragging sliders
/// updates only the small 33^3 LUT buffers (~576 KB) via `queue.write_buffer` with zero reallocations.
pub struct GpuPhotoSession {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: Arc<wgpu::ComputePipeline>,
    pub w: usize,
    pub h: usize,
    lut_n: usize,
    pub mask_w: usize,
    pub mask_h: usize,
    pub gain_w: usize,
    pub gain_h: usize,
    u_buf: wgpu::Buffer,
    src_buf: wgpu::Buffer,
    lut_bg_buf: wgpu::Buffer,
    lut_sk_buf: wgpu::Buffer,
    skin_buf: wgpu::Buffer,
    gain_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

fn pack_rgb8_u32(rgb8: &[u8], n: usize) -> Vec<u32> {
    let mut out = vec![0u32; n];
    out.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let r = rgb8[i * 3] as u32;
        let g = rgb8[i * 3 + 1] as u32;
        let b = rgb8[i * 3 + 2] as u32;
        *dst = r | (g << 8) | (b << 16) | (255 << 24);
    });
    out
}

fn lut_to_vec4(lut: &Lut3D) -> Vec<[f32; 4]> {
    lut.data.iter().map(|c| [c[0], c[1], c[2], 0.0]).collect()
}

fn gain3_to_vec4(gain_rgb: &[f32]) -> Vec<[f32; 4]> {
    if gain_rgb.is_empty() {
        return vec![[0.0; 4]; 1];
    }
    gain_rgb
        .chunks_exact(3)
        .map(|g| [g[0], g[1], g[2], 0.0])
        .collect()
}

impl GpuRenderer {
    /// Try to initialize a `wgpu` compute device (DX12 / Vulkan / GL / software adapter).
    pub fn try_new() -> Option<Self> {
        pollster::block_on(Self::try_new_async())
    }

    async fn try_new_async() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("retusz_render_main_v1"),
            source: wgpu::ShaderSource::Wgsl(SHADER_MAIN_WGSL.into()),
        });

        let ro_storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let rw_storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("retusz_dual_lut_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: ro_storage, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: ro_storage, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: ro_storage, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: ro_storage, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: ro_storage, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: rw_storage, count: None },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("retusz_dual_lut_pipe_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("retusz_dual_lut_compute_pipe"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Some(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            pipeline: Arc::new(pipeline),
            bgl,
            adapter_name,
        })
    }

    /// Create a persistent GPU photo session for 60 FPS interactive slider updates.
    #[allow(clippy::too_many_arguments)]
    pub fn create_session(
        &self,
        rgb8: &[u8],
        w: usize,
        h: usize,
        lut_bg: &Lut3D,
        lut_sk: &Lut3D,
        skin_mask: &[f32],
        mask_w: usize,
        mask_h: usize,
        gain_rgb: &[f32],
        gain_w: usize,
        gain_h: usize,
    ) -> GpuPhotoSession {
        let n = (w * h).max(1);
        let src_packed = pack_rgb8_u32(rgb8, w * h);
        let lut_bg_v4 = lut_to_vec4(lut_bg);
        let lut_sk_v4 = lut_to_vec4(lut_sk);
        let mask_slice: Vec<f32> = if skin_mask.is_empty() || mask_w == 0 || mask_h == 0 {
            vec![0.0f32; 1]
        } else {
            skin_mask.to_vec()
        };
        let gain_v4 = gain3_to_vec4(gain_rgb);

        let u0 = Uniforms {
            width: w as u32,
            height: h as u32,
            lut_n: lut_bg.n as u32,
            show_clip: 0,
            show_mask: 0,
            mask_w: if skin_mask.is_empty() { 0 } else { mask_w as u32 },
            mask_h: if skin_mask.is_empty() { 0 } else { mask_h as u32 },
            gain_w: if gain_rgb.is_empty() { 0 } else { gain_w as u32 },
            gain_h: if gain_rgb.is_empty() { 0 } else { gain_h as u32 },
            vignette: 0.0,
            _pad0: 0.0,
            _pad1: 0.0,
        };

        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u_buf"),
            contents: bytemuck::bytes_of(&u0),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let src_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("src_buf"),
            contents: bytemuck::cast_slice(&src_packed),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let lut_bg_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lut_bg_buf"),
            contents: bytemuck::cast_slice(&lut_bg_v4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let lut_sk_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lut_sk_buf"),
            contents: bytemuck::cast_slice(&lut_sk_v4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let skin_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_buf"),
            contents: bytemuck::cast_slice(&mask_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let gain_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gain_buf"),
            contents: bytemuck::cast_slice(&gain_v4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let byte_size = (n * std::mem::size_of::<u32>()) as u64;
        let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dst_buf"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read_buf"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("retusz_session_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: lut_bg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lut_sk_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: skin_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: gain_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: dst_buf.as_entire_binding() },
            ],
        });

        GpuPhotoSession {
            device: self.device.clone(),
            queue: self.queue.clone(),
            pipeline: self.pipeline.clone(),
            w,
            h,
            lut_n: lut_bg.n,
            mask_w: if skin_mask.is_empty() { 0 } else { mask_w },
            mask_h: if skin_mask.is_empty() { 0 } else { mask_h },
            gain_w: if gain_rgb.is_empty() { 0 } else { gain_w },
            gain_h: if gain_rgb.is_empty() { 0 } else { gain_h },
            u_buf,
            src_buf,
            lut_bg_buf,
            lut_sk_buf,
            skin_buf,
            gain_buf,
            dst_buf,
            read_buf,
            bg,
        }
    }

    /// One-shot dual-LUT + bilinear skin mask + 3-channel spatial gain GPU render.
    #[allow(clippy::too_many_arguments)]
    pub fn render_studio_dual_lut(
        &self,
        rgb8: &[u8],
        w: usize,
        h: usize,
        lut_bg: &Lut3D,
        lut_sk: &Lut3D,
        skin_mask: &[f32],
        mask_w: usize,
        mask_h: usize,
        gain_rgb: &[f32],
        gain_w: usize,
        gain_h: usize,
        opts: StudioFrameOpts,
    ) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let session = self.create_session(
            rgb8, w, h, lut_bg, lut_sk, skin_mask, mask_w, mask_h, gain_rgb, gain_w, gain_h,
        );
        session.dispatch(opts)
    }

    /// Backwards-compatible single-LUT + scalar gain GPU render.
    pub fn render_lut_gain(
        &self,
        rgb8: &[u8],
        w: usize,
        h: usize,
        lut: &Lut3D,
        gain: &[f32],
        vignette: f32,
        show_clip: bool,
    ) -> Vec<u8> {
        let mut gain3 = vec![0.0f32; gain.len() * 3];
        for (i, &g) in gain.iter().enumerate() {
            gain3[i * 3] = g;
            gain3[i * 3 + 1] = g;
            gain3[i * 3 + 2] = g;
        }
        self.render_studio_dual_lut(
            rgb8,
            w,
            h,
            lut,
            lut,
            &[],
            0,
            0,
            &gain3,
            w,
            h,
            StudioFrameOpts { vignette, show_clip, show_mask: false },
        )
    }
}

impl GpuPhotoSession {
    /// Update only the dual 33^3 LUTs on the GPU (~576 KB write, zero buffer reallocations).
    pub fn update_luts(&self, lut_bg: &Lut3D, lut_sk: &Lut3D) {
        let bg_v4 = lut_to_vec4(lut_bg);
        let sk_v4 = lut_to_vec4(lut_sk);
        self.queue.write_buffer(&self.lut_bg_buf, 0, bytemuck::cast_slice(&bg_v4));
        self.queue.write_buffer(&self.lut_sk_buf, 0, bytemuck::cast_slice(&sk_v4));
    }

    /// Update spatial skin mask / 3-channel gain buffers when dimensions match the session.
    pub fn update_spatial_same_size(&self, skin_mask: Option<&[f32]>, gain_rgb: Option<&[f32]>) {
        if let Some(m) = skin_mask {
            if m.len() == self.mask_w * self.mask_h && !m.is_empty() {
                self.queue.write_buffer(&self.skin_buf, 0, bytemuck::cast_slice(m));
            }
        }
        if let Some(g) = gain_rgb {
            if g.len() == self.gain_w * self.gain_h * 3 && !g.is_empty() {
                let gv4 = gain3_to_vec4(g);
                self.queue.write_buffer(&self.gain_buf, 0, bytemuck::cast_slice(&gv4));
            }
        }
    }

    /// Update source pixels (e.g. after D&B / heal stroke) with matching dimensions.
    pub fn update_source_same_size(&self, rgb8: &[u8]) {
        if rgb8.len() == self.w * self.h * 3 {
            let packed = pack_rgb8_u32(rgb8, self.w * self.h);
            self.queue.write_buffer(&self.src_buf, 0, bytemuck::cast_slice(&packed));
        }
    }

    /// Execute the WGSL dual-LUT + spatial gain compute shader and read back RGB8.
    pub fn dispatch(&self, opts: StudioFrameOpts) -> Vec<u8> {
        let n = self.w * self.h;
        if n == 0 {
            return Vec::new();
        }
        let u = Uniforms {
            width: self.w as u32,
            height: self.h as u32,
            lut_n: self.lut_n as u32,
            show_clip: u32::from(opts.show_clip),
            show_mask: u32::from(opts.show_mask),
            mask_w: self.mask_w as u32,
            mask_h: self.mask_h as u32,
            gain_w: self.gain_w as u32,
            gain_h: self.gain_h as u32,
            vignette: opts.vignette,
            _pad0: 0.0,
            _pad1: 0.0,
        };
        self.queue.write_buffer(&self.u_buf, 0, bytemuck::bytes_of(&u));

        let byte_size = (n * std::mem::size_of::<u32>()) as u64;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &self.bg, &[]);
            let gx = ((self.w as u32) + 15) / 16;
            let gy = ((self.h as u32) + 15) / 16;
            cpass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&self.dst_buf, 0, &self.read_buf, 0, byte_size);
        self.queue.submit(Some(enc.finish()));

        let slice = self.read_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);

        let data = slice.get_mapped_range();
        let out_packed: &[u32] = bytemuck::cast_slice(&data);
        let mut out_rgb8 = vec![0u8; n * 3];
        out_rgb8.par_chunks_mut(3).zip(out_packed.par_iter()).for_each(|(dst, &p)| {
            dst[0] = (p & 0xFF) as u8;
            dst[1] = ((p >> 8) & 0xFF) as u8;
            dst[2] = ((p >> 16) & 0xFF) as u8;
        });
        drop(data);
        self.read_buf.unmap();
        out_rgb8
    }
}

#[inline]
fn sample_mask_cpu(mask: &[f32], mw: usize, mh: usize, x: usize, y: usize, w: usize, h: usize) -> f32 {
    if mask.is_empty() || mw == 0 || mh == 0 {
        return 0.0;
    }
    if mw == w && mh == h {
        return mask[y * mw + x].clamp(0.0, 1.0);
    }
    let fx = ((x as f32 + 0.5) * (mw as f32 / w.max(1) as f32) - 0.5).clamp(0.0, (mw - 1) as f32);
    let fy = ((y as f32 + 0.5) * (mh as f32 / h.max(1) as f32) - 0.5).clamp(0.0, (mh - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(mw - 1);
    let y1 = (y0 + 1).min(mh - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let v00 = mask[y0 * mw + x0];
    let v10 = mask[y0 * mw + x1];
    let v01 = mask[y1 * mw + x0];
    let v11 = mask[y1 * mw + x1];
    ((v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy).clamp(0.0, 1.0)
}

#[inline]
fn sample_gain3_cpu(gain: &[f32], gw: usize, gh: usize, x: usize, y: usize, w: usize, h: usize) -> [f32; 3] {
    if gain.is_empty() || gw == 0 || gh == 0 {
        return [0.0; 3];
    }
    if gw == w && gh == h {
        let i = (y * gw + x) * 3;
        return [gain[i], gain[i + 1], gain[i + 2]];
    }
    let fx = ((x as f32 + 0.5) * (gw as f32 / w.max(1) as f32) - 0.5).clamp(0.0, (gw - 1) as f32);
    let fy = ((y as f32 + 0.5) * (gh as f32 / h.max(1) as f32) - 0.5).clamp(0.0, (gh - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let v00 = gain[(y0 * gw + x0) * 3 + c];
        let v10 = gain[(y0 * gw + x1) * 3 + c];
        let v01 = gain[(y1 * gw + x0) * 3 + c];
        let v11 = gain[(y1 * gw + x1) * 3 + c];
        out[c] = (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy;
    }
    out
}

#[inline]
fn apply_gain_soft_knee_cpu(acc: f32, g: f32) -> f32 {
    let v_lin = acc * g;
    if g <= 1.0 || v_lin <= 0.72 {
        v_lin.clamp(0.0, 1.0)
    } else {
        let k = acc.max(0.72);
        let d = v_lin - k;
        let hr = (1.0 - k).max(0.0);
        (k + (d * hr) / (d + hr + 1e-6)).clamp(0.0, 1.0)
    }
}

/// Parallel `rayon` CPU fallback matching `SHADER_MAIN_WGSL` (dual LUT + bilinear skin mask +
/// bilinear 3-channel gain + soft-knee + AI mask overlay + clipping zebra) to `<= 1/255`.
/// Specialized fast paths eliminate per-pixel branches when skin LUT split, spatial gain,
/// vignette, or overlays are inactive (~3× faster on full-resolution previews).
#[allow(clippy::too_many_arguments)]
pub fn render_studio_dual_lut_cpu(
    rgb8: &[u8],
    w: usize,
    h: usize,
    lut_bg: &Lut3D,
    lut_sk: &Lut3D,
    skin_mask: &[f32],
    mask_w: usize,
    mask_h: usize,
    gain_rgb: &[f32],
    gain_w: usize,
    gain_h: usize,
    opts: StudioFrameOpts,
) -> Vec<u8> {
    let n = w * h;
    let mut out = vec![0u8; n * 3];
    let inv255 = 1.0 / 255.0f32;
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    let has_mask = !skin_mask.is_empty() && mask_w > 0 && mask_h > 0;
    let dual_lut = has_mask && (lut_bg.n != lut_sk.n || lut_bg.data != lut_sk.data);
    let mask_same = has_mask && mask_w == w && mask_h == h;
    let has_gain = !gain_rgb.is_empty() && gain_w > 0 && gain_h > 0;
    let gain_same = has_gain && gain_w == w && gain_h == h;
    let has_vig = opts.vignette.abs() > 1e-4;
    let need_mask_val = dual_lut || opts.show_mask;
    let simple_out = !opts.show_clip && !opts.show_mask;

    out.par_chunks_mut(w * 3)
        .zip(rgb8.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let ny = y as f32 * inv_h - 0.5;
            let ny2 = ny * ny;
            let row_off = y * w;
            for x in 0..w {
                let x3 = x * 3;
                let s = [
                    src_row[x3] as f32 * inv255,
                    src_row[x3 + 1] as f32 * inv255,
                    src_row[x3 + 2] as f32 * inv255,
                ];
                let sk = if need_mask_val {
                    if mask_same {
                        skin_mask[row_off + x].clamp(0.0, 1.0)
                    } else {
                        sample_mask_cpu(skin_mask, mask_w, mask_h, x, y, w, h)
                    }
                } else {
                    0.0
                };
                let mut c = if !dual_lut || sk <= 1e-4 {
                    lut_bg.sample_tetra(s)
                } else if sk >= 0.9999 {
                    lut_sk.sample_tetra(s)
                } else {
                    let cb = lut_bg.sample_tetra(s);
                    let cs = lut_sk.sample_tetra(s);
                    [
                        cb[0] + sk * (cs[0] - cb[0]),
                        cb[1] + sk * (cs[1] - cb[1]),
                        cb[2] + sk * (cs[2] - cb[2]),
                    ]
                };

                let vig_mul = if has_vig {
                    let nx = x as f32 * inv_w - 0.5;
                    let r2 = 2.2 * (nx * nx + ny2);
                    (1.0 + 0.55 * opts.vignette * r2 * r2).clamp(0.25, 1.75)
                } else {
                    1.0
                };

                if has_gain {
                    let g3 = if gain_same {
                        let gi = (row_off + x) * 3;
                        [gain_rgb[gi], gain_rgb[gi + 1], gain_rgb[gi + 2]]
                    } else {
                        sample_gain3_cpu(gain_rgb, gain_w, gain_h, x, y, w, h)
                    };
                    for ch in 0..3 {
                        let g = (1.0 + g3[ch]) * vig_mul;
                        if (g - 1.0).abs() > 1e-4 {
                            c[ch] = apply_gain_soft_knee_cpu(c[ch], g);
                        }
                    }
                } else if has_vig {
                    for ch in 0..3 {
                        c[ch] = apply_gain_soft_knee_cpu(c[ch], vig_mul);
                    }
                }

                if simple_out {
                    dst_row[x3] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[x3 + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[x3 + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    continue;
                }

                let raw_r = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let raw_g = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let raw_b = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

                if opts.show_mask && sk > 0.02 {
                    let ov_a = 0.42 * sk;
                    c[0] = c[0] + ov_a * (0.94 - c[0]);
                    c[1] = c[1] + ov_a * (0.22 - c[1]);
                    c[2] = c[2] + ov_a * (0.30 - c[2]);
                }

                let mut ro = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let mut go = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let mut bo = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                if opts.show_clip {
                    if raw_r >= 254 || raw_g >= 254 || raw_b >= 254 {
                        ro = 245; go = 55; bo = 55;
                    } else if raw_r <= 1 && raw_g <= 1 && raw_b <= 1 {
                        ro = 55; go = 135; bo = 250;
                    }
                }
                dst_row[x3] = ro;
                dst_row[x3 + 1] = go;
                dst_row[x3 + 2] = bo;
            }
        });
    out
}

/// Parallel `rayon` direct RGBA8 (`[R, G, B, 255]`) renderer for zero-copy GUI texture upload.
/// Eliminates the single-threaded RGB8 → RGBA8 conversion on the UI thread!
#[allow(clippy::too_many_arguments)]
pub fn render_studio_dual_lut_rgba_cpu(
    rgb8: &[u8],
    w: usize,
    h: usize,
    lut_bg: &Lut3D,
    lut_sk: &Lut3D,
    skin_mask: &[f32],
    mask_w: usize,
    mask_h: usize,
    gain_rgb: &[f32],
    gain_w: usize,
    gain_h: usize,
    opts: StudioFrameOpts,
) -> Vec<u8> {
    let n = w * h;
    let mut out = vec![255u8; n * 4];
    let inv255 = 1.0 / 255.0f32;
    let inv_w = 1.0 / w.max(1) as f32;
    let inv_h = 1.0 / h.max(1) as f32;
    let has_mask = !skin_mask.is_empty() && mask_w > 0 && mask_h > 0;
    let dual_lut = has_mask && (lut_bg.n != lut_sk.n || lut_bg.data != lut_sk.data);
    let mask_same = has_mask && mask_w == w && mask_h == h;
    let has_gain = !gain_rgb.is_empty() && gain_w > 0 && gain_h > 0;
    let gain_same = has_gain && gain_w == w && gain_h == h;
    let has_vig = opts.vignette.abs() > 1e-4;
    let need_mask_val = dual_lut || opts.show_mask;
    let simple_out = !opts.show_clip && !opts.show_mask;

    out.par_chunks_mut(w * 4)
        .zip(rgb8.par_chunks(w * 3))
        .enumerate()
        .for_each(|(y, (dst_row, src_row))| {
            let ny = y as f32 * inv_h - 0.5;
            let ny2 = ny * ny;
            let row_off = y * w;
            for x in 0..w {
                let x3 = x * 3;
                let x4 = x * 4;
                let s = [
                    src_row[x3] as f32 * inv255,
                    src_row[x3 + 1] as f32 * inv255,
                    src_row[x3 + 2] as f32 * inv255,
                ];
                let sk = if need_mask_val {
                    if mask_same {
                        skin_mask[row_off + x].clamp(0.0, 1.0)
                    } else {
                        sample_mask_cpu(skin_mask, mask_w, mask_h, x, y, w, h)
                    }
                } else {
                    0.0
                };
                let mut c = if !dual_lut || sk <= 1e-4 {
                    lut_bg.sample_tetra(s)
                } else if sk >= 0.9999 {
                    lut_sk.sample_tetra(s)
                } else {
                    let cb = lut_bg.sample_tetra(s);
                    let cs = lut_sk.sample_tetra(s);
                    [
                        cb[0] + sk * (cs[0] - cb[0]),
                        cb[1] + sk * (cs[1] - cb[1]),
                        cb[2] + sk * (cs[2] - cb[2]),
                    ]
                };

                let vig_mul = if has_vig {
                    let nx = x as f32 * inv_w - 0.5;
                    let r2 = 2.2 * (nx * nx + ny2);
                    (1.0 + 0.55 * opts.vignette * r2 * r2).clamp(0.25, 1.75)
                } else {
                    1.0
                };

                if has_gain {
                    let g3 = if gain_same {
                        let gi = (row_off + x) * 3;
                        [gain_rgb[gi], gain_rgb[gi + 1], gain_rgb[gi + 2]]
                    } else {
                        sample_gain3_cpu(gain_rgb, gain_w, gain_h, x, y, w, h)
                    };
                    for ch in 0..3 {
                        let g = (1.0 + g3[ch]) * vig_mul;
                        if (g - 1.0).abs() > 1e-4 {
                            c[ch] = apply_gain_soft_knee_cpu(c[ch], g);
                        }
                    }
                } else if has_vig {
                    for ch in 0..3 {
                        c[ch] = apply_gain_soft_knee_cpu(c[ch], vig_mul);
                    }
                }

                if simple_out {
                    dst_row[x4] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[x4 + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[x4 + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[x4 + 3] = 255;
                    continue;
                }

                let raw_r = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let raw_g = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let raw_b = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

                if opts.show_mask && sk > 0.02 {
                    let ov_a = 0.42 * sk;
                    c[0] = c[0] + ov_a * (0.94 - c[0]);
                    c[1] = c[1] + ov_a * (0.22 - c[1]);
                    c[2] = c[2] + ov_a * (0.30 - c[2]);
                }

                let mut ro = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let mut go = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                let mut bo = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                if opts.show_clip {
                    if raw_r >= 254 || raw_g >= 254 || raw_b >= 254 {
                        ro = 245; go = 55; bo = 55;
                    } else if raw_r <= 1 && raw_g <= 1 && raw_b <= 1 {
                        ro = 55; go = 135; bo = 250;
                    }
                }
                dst_row[x4] = ro;
                dst_row[x4 + 1] = go;
                dst_row[x4 + 2] = bo;
                dst_row[x4 + 3] = 255;
            }
        });
    out
}

/// Backwards-compatible CPU fallback matching `render_lut_gain`.
pub fn render_lut_gain_cpu(
    rgb8: &[u8],
    w: usize,
    h: usize,
    lut: &Lut3D,
    gain: &[f32],
    vignette: f32,
    show_clip: bool,
) -> Vec<u8> {
    let mut gain3 = vec![0.0f32; gain.len() * 3];
    for (i, &g) in gain.iter().enumerate() {
        gain3[i * 3] = g;
        gain3[i * 3 + 1] = g;
        gain3[i * 3 + 2] = g;
    }
    render_studio_dual_lut_cpu(
        rgb8,
        w,
        h,
        lut,
        lut,
        &[],
        0,
        0,
        &gain3,
        w,
        h,
        StudioFrameOpts { vignette, show_clip, show_mask: false },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_shifted_lut(dr: f32, dg: f32, db: f32) -> Lut3D {
        let mut lut = Lut3D::identity(33);
        for c in &mut lut.data {
            c[0] = (c[0] + dr).clamp(0.0, 1.0);
            c[1] = (c[1] + dg).clamp(0.0, 1.0);
            c[2] = (c[2] + db).clamp(0.0, 1.0);
        }
        lut
    }

    #[test]
    fn test_gpu_or_cpu_lut_shader_pipeline() {
        let (w, h) = (32usize, 24usize);
        let mut src = vec![0u8; w * h * 3];
        for i in 0..(w * h) {
            src[i * 3] = ((i * 7) % 256) as u8;
            src[i * 3 + 1] = ((i * 13) % 256) as u8;
            src[i * 3 + 2] = ((i * 19) % 256) as u8;
        }
        let lut = Lut3D::identity(33);
        let gain = vec![0.05f32; w * h];
        let cpu_out = render_lut_gain_cpu(&src, w, h, &lut, &gain, -0.1, false);
        assert_eq!(cpu_out.len(), src.len());

        if let Some(gpu) = GpuRenderer::try_new() {
            let gpu_out = gpu.render_lut_gain(&src, w, h, &lut, &gain, -0.1, false);
            for i in 0..src.len() {
                assert!(
                    (cpu_out[i] as i32 - gpu_out[i] as i32).abs() <= 1,
                    "mismatch at {i}: cpu={} gpu={}",
                    cpu_out[i],
                    gpu_out[i]
                );
            }
        }
    }

    #[test]
    fn test_dual_lut_skin_mask_bilinear_separation() {
        let (w, h) = (64usize, 64usize);
        let src = vec![128u8; w * h * 3];
        let lut_bg = make_shifted_lut(-0.20, 0.0, 0.20); // cool background
        let lut_sk = make_shifted_lut(0.20, 0.05, -0.20); // warm skin
        // Quarter-res mask (16x16): right half is skin (1.0), left half is background (0.0)
        let (mw, mh) = (16usize, 16usize);
        let mut mask = vec![0.0f32; mw * mh];
        for y in 0..mh {
            for x in (mw / 2)..mw {
                mask[y * mw + x] = 1.0;
            }
        }
        let opts = StudioFrameOpts::default();
        let cpu = render_studio_dual_lut_cpu(&src, w, h, &lut_bg, &lut_sk, &mask, mw, mh, &[], 0, 0, opts);

        // Left pixel -> lut_bg (blue > red)
        let li = (32 * w + 8) * 3;
        assert!(cpu[li + 2] > cpu[li] + 60, "left bg should follow lut_bg: {:?}", &cpu[li..li + 3]);
        // Right pixel -> lut_sk (red > blue)
        let ri = (32 * w + 56) * 3;
        assert!(cpu[ri] > cpu[ri + 2] + 60, "right skin should follow lut_sk: {:?}", &cpu[ri..ri + 3]);

        if let Some(gpu) = GpuRenderer::try_new() {
            let g = gpu.render_studio_dual_lut(&src, w, h, &lut_bg, &lut_sk, &mask, mw, mh, &[], 0, 0, opts);
            for i in 0..cpu.len() {
                assert!((cpu[i] as i32 - g[i] as i32).abs() <= 1);
            }
        }
    }

    #[test]
    fn test_quarter_res_3ch_gain_and_soft_knee_highlight_protection() {
        let (w, h) = (32usize, 32usize);
        let src = vec![210u8; w * h * 3]; // bright highlight (~0.82)
        let lut = Lut3D::identity(33);
        let (gw, gh) = (8usize, 8usize);
        // Strong red lift (+0.60), green neutral (0.0), blue cut (-0.30)
        let mut gain3 = vec![0.0f32; gw * gh * 3];
        for i in 0..(gw * gh) {
            gain3[i * 3] = 0.60;
            gain3[i * 3 + 1] = 0.0;
            gain3[i * 3 + 2] = -0.30;
        }
        let cpu = render_studio_dual_lut_cpu(
            &src, w, h, &lut, &lut, &[], 0, 0, &gain3, gw, gh, StudioFrameOpts::default(),
        );
        let pi = (16 * w + 16) * 3;
        // Soft knee prevents hard 255 clipping on +0.60 highlight boost!
        assert!(cpu[pi] > 220 && cpu[pi] < 252, "soft knee failed: R={}", cpu[pi]);
        assert!((cpu[pi + 1] as i32 - 210).abs() <= 1, "G should stay ~210, got {}", cpu[pi + 1]);
        assert!(cpu[pi + 2] < 160, "B should drop, got {}", cpu[pi + 2]);
    }

    #[test]
    fn test_ai_mask_overlay_and_clipping_zebra() {
        let (w, h) = (16usize, 16usize);
        let mut src = vec![120u8; w * h * 3];
        src[0] = 255; src[1] = 255; src[2] = 255; // clipped white
        src[3] = 0; src[4] = 0; src[5] = 0;       // clipped black
        let lut = Lut3D::identity(33);
        let mask = vec![1.0f32; w * h];

        let ov = render_studio_dual_lut_cpu(
            &src, w, h, &lut, &lut, &mask, w, h, &[], 0, 0,
            StudioFrameOpts { vignette: 0.0, show_clip: true, show_mask: true },
        );
        // Clipped white -> red zebra (245, 55, 55), clipped black -> blue zebra (55, 135, 250)
        assert_eq!(&ov[0..3], &[245, 55, 55]);
        assert_eq!(&ov[3..6], &[55, 135, 250]);
        // Midtone pixel with mask=1.0 -> crimson tint (R > G + 40)
        let mi = (8 * w + 8) * 3;
        assert!(ov[mi] > ov[mi + 1] + 40, "AI mask overlay not visible: {:?}", &ov[mi..mi + 3]);
    }

    #[test]
    fn test_gpu_session_multi_frame_update_and_cpu_parity() {
        let (w, h) = (48usize, 32usize);
        let src = vec![140u8; w * h * 3];
        let lut1 = make_shifted_lut(0.10, -0.05, 0.0);
        let lut2 = make_shifted_lut(-0.15, 0.12, 0.08);
        let mask = vec![0.5f32; 12 * 8];
        let gain3 = vec![0.04f32; 12 * 8 * 3];
        let opts = StudioFrameOpts { vignette: -0.2, show_clip: false, show_mask: false };

        let cpu2 = render_studio_dual_lut_cpu(&src, w, h, &lut2, &lut1, &mask, 12, 8, &gain3, 12, 8, opts);
        assert_eq!(cpu2.len(), src.len());

        if let Some(gpu) = GpuRenderer::try_new() {
            let sess = gpu.create_session(&src, w, h, &lut1, &lut2, &mask, 12, 8, &gain3, 12, 8);
            let _f1 = sess.dispatch(opts);
            sess.update_luts(&lut2, &lut1);
            let f2 = sess.dispatch(opts);
            for i in 0..cpu2.len() {
                assert!(
                    (cpu2[i] as i32 - f2[i] as i32).abs() <= 1,
                    "session parity mismatch at {i}: cpu={} gpu={}",
                    cpu2[i],
                    f2[i]
                );
            }
        }
    }
}

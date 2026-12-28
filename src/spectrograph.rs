/*
 * // Copyright (c) Radzivon Bartoshyk 12/2025. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use crate::cache::{LUT_F32_STEPS, LUT12_SIZE, colormap_lut_12bit, colormap_lut_f32};
use crate::err::{SpectrographError, try_vec};
use crate::mla::fmla;
use crate::normalizer::{NormFloat, PowerCell, UnitSink, normalize};
use crate::{Interpolator, SpectrographFrame, SpectrographOptions};
use num_complex::Complex;
use pic_scale::{ImageSize, ImageStore, ImageStoreMut, Resampling};
use std::sync::Arc;

pub(crate) struct ColormapHandle<'a> {
    pub(crate) r_slice: &'a [f32],
    pub(crate) g_slice: &'a [f32],
    pub(crate) b_slice: &'a [f32],
    pub(crate) cap: f32,
}

impl ColormapHandle<'_> {
    /// Color at `x` in `[0, 1]`, interpolated linearly between the two nearest table entries.
    #[inline(always)]
    pub(crate) fn interpolate(&self, x: f32) -> [u8; 3] {
        let pos = (x * self.cap).max(0.).min(self.cap);
        let a = pos.floor();
        let f = pos - a;
        let i0 = a as usize;
        let i1 = (i0 + 1).min(self.r_slice.len() - 1);
        let lerp = |s: &[f32]| (fmla(s[i1] - s[i0], f, s[i0]) * 255.).round() as u8;
        [lerp(self.r_slice), lerp(self.g_slice), lerp(self.b_slice)]
    }
}

fn validate_plan<T: Copy, const N: usize>(
    plan: &Resampling<T, N>,
    src: ImageSize,
    dst: ImageSize,
) -> Result<(), SpectrographError> {
    if plan.source_size() != src {
        return Err(SpectrographError::Generic(format!(
            "Invalid source size in passed context, expected {:?}, but got {:?}",
            src,
            plan.source_size(),
        )));
    }
    if plan.target_size() != dst {
        return Err(SpectrographError::Generic(format!(
            "Invalid target size in passed context, expected {:?}, but got {:?}",
            dst,
            plan.target_size()
        )));
    }
    Ok(())
}

/// Writes packed `[r, g, b, 255]` colors as RGB (`N = 3`) or RGBA (`N = 4`).
#[inline(always)]
fn write_pixels<S: Copy, const N: usize>(src: &[S], dst: &mut [u8], color: impl Fn(S) -> u32) {
    if N == 4 {
        for (&s, px) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
            *px = color(s).to_le_bytes();
        }
        return;
    }
    // RGB: four pixels as three 32-bit words.
    let (src4, src_tail) = src.as_chunks::<4>();
    let (dst12, dst_tail) = dst.as_chunks_mut::<12>();
    for (s, d) in src4.iter().zip(dst12.iter_mut()) {
        let c0 = color(s[0]) & 0x00ff_ffff;
        let c1 = color(s[1]) & 0x00ff_ffff;
        let c2 = color(s[2]) & 0x00ff_ffff;
        let c3 = color(s[3]) & 0x00ff_ffff;
        let w0 = c0 | (c1 << 24);
        let w1 = (c1 >> 8) | (c2 << 16);
        let w2 = (c2 >> 16) | (c3 << 8);
        d[0..4].copy_from_slice(&w0.to_le_bytes());
        d[4..8].copy_from_slice(&w1.to_le_bytes());
        d[8..12].copy_from_slice(&w2.to_le_bytes());
    }
    for (&s, px) in src_tail
        .iter()
        .zip(dst_tail.as_chunks_mut::<3>().0.iter_mut())
    {
        let c = color(s).to_le_bytes();
        *px = [c[0], c[1], c[2]];
    }
}

/// Reuse the normalized plane at native size. Otherwise drop it before allocating the color image.
fn resample<S: UnitSink + std::fmt::Debug>(
    norm: Vec<S>,
    src_size: ImageSize,
    dst_size: ImageSize,
    plan: Option<&Resampling<S, 1>>,
    bit_depth: usize,
    make_plan: impl FnOnce() -> Result<Arc<Resampling<S, 1>>, pic_scale::PicScaleError>,
) -> Result<Vec<S>, SpectrographError> {
    if let Some(plan) = plan {
        validate_plan(plan, src_size, dst_size)?;
    }
    if src_size == dst_size {
        return Ok(norm);
    }
    let owned;
    let plan = match plan {
        Some(plan) => plan,
        None => {
            owned = make_plan().map_err(|x| SpectrographError::Generic(x.to_string()))?;
            owned.as_ref()
        }
    };
    let mut pixels = try_vec![S::default(); dst_size.width * dst_size.height];
    let mut resized = ImageStoreMut::<S, 1>::borrow(&mut pixels, dst_size.width, dst_size.height)
        .map_err(|x| SpectrographError::Generic(x.to_string()))?;
    resized.bit_depth = bit_depth;
    let s_frame = ImageStore::<S, 1>::borrow(&norm, src_size.width, src_size.height)
        .map_err(|x| SpectrographError::Generic(x.to_string()))?;
    plan.resample(&s_frame, &mut resized)
        .map_err(|x| SpectrographError::Generic(x.to_string()))?;
    Ok(pixels)
}

fn colorize<S: Copy + Sync, const N: usize>(
    pixels: &[S],
    color: impl Fn(S) -> u32 + Sync,
) -> Result<Vec<u8>, SpectrographError> {
    let mut img = try_vec![0u8; pixels.len() * N];
    #[cfg(feature = "parallel")]
    if let Some(pool) = crate::worker_pool(pixels.len(), 192 * 1024) {
        use novtb::{ParallelZonedIterator, TbSliceMut};

        // Split on whole groups of four pixels so only the last chunk can have a tail.
        const CHUNK: usize = 16 * 1024;
        img.tb_par_chunks_mut(CHUNK * N)
            .for_each_enumerated(&pool, |i, dst| {
                let start = i * CHUNK;
                write_pixels::<S, N>(&pixels[start..start + dst.len() / N], dst, &color);
            });
        return Ok(img);
    }
    write_pixels::<S, N>(pixels, &mut img, color);
    Ok(img)
}

/// Normalizes, resamples and colors a frame. `accurate` selects resampling in `f32` instead
/// of 12-bit integers.
fn render<T: NormFloat, P: PowerCell<T> + Clone, const N: usize>(
    frame: &SpectrographFrame<P>,
    options: SpectrographOptions,
    accurate: bool,
) -> Result<Vec<u8>, SpectrographError>
where
    [P]: ToOwned<Owned = Vec<P>>,
{
    let (width, height) = (frame.width, frame.height);
    let (out_width, out_height) = (options.out_width, options.out_height);
    if width == 0 || height == 0 || out_width == 0 || out_height == 0 {
        return Err(SpectrographError::ZeroBaseSized);
    }
    let cells = width
        .checked_mul(height)
        .ok_or(SpectrographError::PointerOverflow)?;
    if frame.data.len() != cells {
        return Err(SpectrographError::InvalidFrameSize(cells, frame.data.len()));
    }
    out_width
        .checked_mul(out_height)
        .and_then(|x| x.checked_mul(N))
        .ok_or(SpectrographError::PointerOverflow)?;

    let src_size = ImageSize::new(width, height);
    let dst_size = ImageSize::new(out_width, out_height);
    let scaler = || options.interpolator.scaler(src_size, dst_size);

    if accurate {
        let norm = normalize::<T, P, f32>(frame.data.as_ref(), options.normalizer, width)?;
        let plan = options
            .context
            .as_ref()
            .map(|ctx| ctx.scaler_accurate.as_ref());
        let pixels = resample(norm, src_size, dst_size, plan, 0, || {
            scaler().plan_planar_resampling_f32(src_size, dst_size)
        })?;
        let lut = colormap_lut_f32(options.colormap);
        colorize::<f32, N>(&pixels, |x| {
            // Saturating float-to-unsigned casts map NaN and negatives to zero.
            lut[((x * LUT_F32_STEPS as f32 + 0.5) as usize).min(LUT_F32_STEPS)]
        })
    } else {
        let norm = normalize::<T, P, u16>(frame.data.as_ref(), options.normalizer, width)?;
        let plan = options.context.as_ref().map(|ctx| ctx.scaler.as_ref());
        let pixels = resample(norm, src_size, dst_size, plan, 12, || {
            scaler().plan_planar_resampling16(src_size, dst_size, 12)
        })?;
        let lut = colormap_lut_12bit(options.colormap);
        colorize::<u16, N>(&pixels, |x| lut[(x as usize).min(LUT12_SIZE - 1)])
    }
}

macro_rules! renderer {
    ($(#[$doc:meta])* $name:ident, $cell:ty, $float:ty, $channels:expr, $accurate:expr) => {
        $(#[$doc])*
        pub fn $name(
            frame: &SpectrographFrame<$cell>,
            options: SpectrographOptions,
        ) -> Result<Vec<u8>, SpectrographError> {
            let accurate = $accurate(options.interpolator);
            render::<$float, $cell, $channels>(frame, options, accurate)
        }
    };
}

// Complex frames resample in f32 for every interpolator but `Fast`.
fn complex_accurate(i: Interpolator) -> bool {
    i != Interpolator::Fast
}

// Real frames resample in f32 only for `SuperHighQuality`.
fn real_accurate(i: Interpolator) -> bool {
    i == Interpolator::SuperHighQuality
}

renderer!(
    /// Renders a frame of complex `f32` coefficients as RGB, 3 bytes per pixel, rows top to bottom.
    rgb_spectrograph_f32,
    Complex<f32>,
    f32,
    3,
    complex_accurate
);
renderer!(
    /// Renders a frame of complex `f64` coefficients as RGB, 3 bytes per pixel, rows top to bottom.
    rgb_spectrograph_f64,
    Complex<f64>,
    f64,
    3,
    complex_accurate
);
renderer!(
    /// Renders a frame of complex `f32` coefficients as RGBA (alpha 255), rows top to bottom.
    rgba_spectrograph_f32,
    Complex<f32>,
    f32,
    4,
    complex_accurate
);
renderer!(
    /// Renders a frame of complex `f64` coefficients as RGBA (alpha 255), rows top to bottom.
    rgba_spectrograph_f64,
    Complex<f64>,
    f64,
    4,
    complex_accurate
);
renderer!(
    /// Renders a frame of real `f32` values as RGB; the power of a cell is `v²`.
    rgb_real_spectrograph_f32,
    f32,
    f32,
    3,
    real_accurate
);
renderer!(
    /// Renders a frame of real `f64` values as RGB; the power of a cell is `v²`.
    rgb_real_spectrograph_f64,
    f64,
    f64,
    3,
    real_accurate
);
renderer!(
    /// Renders a frame of real `f32` values as RGBA (alpha 255); the power of a cell is `v²`.
    rgba_real_spectrograph_f32,
    f32,
    f32,
    4,
    real_accurate
);
renderer!(
    /// Renders a frame of real `f64` values as RGBA (alpha 255); the power of a cell is `v²`.
    rgba_real_spectrograph_f64,
    f64,
    f64,
    4,
    real_accurate
);

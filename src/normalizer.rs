/*
 * // Copyright (c) Radzivon Bartoshyk 2/2026. All rights reserved.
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
//! Maps spectrogram cells to `[0, 1]` before resampling.
//!
//! Every normalizer is a function of the power `p = |X|²` of a cell. Statistics (the peak
//! power, the mean power) are taken over the finite cells only, and the ratio of a cell to them
//! is formed in the precision of the input, so the image does not depend on the overall scale of
//! the data (no absolute floors, no `f32` overflow of `f64` data). NaN cells are drawn as 0,
//! `+inf` cells as 1.
use crate::err::{SpectrographError, try_vec};
use crate::mla::fmla;
use crate::{Normalizer, SpectroSample};
#[cfg(feature = "parallel")]
use novtb::{ParallelZonedIterator, TbSliceMut};
use num_complex::Complex;
use num_traits::AsPrimitive;
use pxfm::{f_log1p, f_log1pf, f_log10f, f_tanhf};

/// Floating point type a frame can hold, with the few operations normalization needs.
pub(crate) trait NormFloat: SpectroSample + AsPrimitive<f64> {
    fn log1p(self) -> Self;
    fn finite(self) -> bool;
}

impl NormFloat for f32 {
    #[inline(always)]
    fn log1p(self) -> Self {
        f_log1pf(self)
    }

    #[inline(always)]
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl NormFloat for f64 {
    #[inline(always)]
    fn log1p(self) -> Self {
        f_log1p(self)
    }

    #[inline(always)]
    fn finite(self) -> bool {
        self.is_finite()
    }
}

/// A cell of a frame: a complex coefficient or a real value.
pub(crate) trait PowerCell<T>: Copy + Send + Sync {
    /// `|x|²`.
    fn power(self) -> T;
}

impl<T: NormFloat> PowerCell<T> for Complex<T> {
    #[inline(always)]
    fn power(self) -> T {
        fmla(self.re, self.re, self.im * self.im)
    }
}

impl PowerCell<f32> for f32 {
    #[inline(always)]
    fn power(self) -> f32 {
        self * self
    }
}

impl PowerCell<f64> for f64 {
    #[inline(always)]
    fn power(self) -> f64 {
        self * self
    }
}

/// Storage of a normalized value in `[0, 1]`: `f32` as is, `u16` as 12 bits.
pub(crate) trait UnitSink: Copy + Default + Send + Sync + 'static {
    fn from_unit(x: f32) -> Self;
}

impl UnitSink for f32 {
    #[inline(always)]
    fn from_unit(x: f32) -> Self {
        x
    }
}

pub(crate) const BITS12_MAX: f32 = 4095.0; // 2^12 - 1

impl UnitSink for u16 {
    #[inline(always)]
    fn from_unit(x: f32) -> Self {
        // x is in [0, 1]: round half up.
        (x * BITS12_MAX + 0.5) as u16
    }
}

/// Clamps to `[0, 1]`; NaN becomes 0 and `+inf` becomes 1.
#[inline(always)]
pub(crate) fn unit(x: f32) -> f32 {
    if x >= 0.0 { x.min(1.0) } else { 0.0 }
}

pub(crate) fn validate_normalizer(normalizer: Normalizer) -> Result<(), SpectrographError> {
    match normalizer {
        Normalizer::DecibelsDb { floor_db } if !(floor_db.is_finite() && floor_db < 0.0) => {
            Err(SpectrographError::InvalidNormalizer(format!(
                "DecibelsDb floor must be finite and below 0 dB, got {floor_db}"
            )))
        }
        Normalizer::Tanh { gain } if !(gain.is_finite() && gain != 0.0) => {
            Err(SpectrographError::InvalidNormalizer(format!(
                "Tanh gain must be finite and non-zero, got {gain}"
            )))
        }
        _ => Ok(()),
    }
}

/// Largest finite power, or 0.
fn finite_max<T: NormFloat, P: PowerCell<T>>(src: &[P]) -> T {
    #[cfg(feature = "parallel")]
    if let Some(pool) = crate::worker_pool(src.len(), 128 * 1024) {
        // Finite maxima can be reduced in any order. Keep the mean's sum sequential.
        let mut peaks = [T::zero(); crate::MAX_THREADS];
        let len = src.len().div_ceil(pool.thread_count());
        peaks[..pool.thread_count()]
            .tb_par_chunks_mut(1)
            .for_each_enumerated(&pool, |i, peak| {
                let start = i * len;
                peak[0] = finite_max_chunk(&src[start..(start + len).min(src.len())]);
            });
        return peaks
            .into_iter()
            .fold(T::zero(), |m, a| if a > m { a } else { m });
    }
    finite_max_chunk(src)
}

fn finite_max_chunk<T: NormFloat, P: PowerCell<T>>(src: &[P]) -> T {
    // Independent lanes so the reduction is not one serial compare-select chain.
    const LANES: usize = 8;
    let mut acc = [T::zero(); LANES];
    let (chunks, tail) = src.as_chunks::<LANES>();
    for chunk in chunks {
        for (a, &v) in acc.iter_mut().zip(chunk.iter()) {
            let p = v.power();
            let p = if p.finite() { p } else { T::zero() };
            *a = if p > *a { p } else { *a };
        }
    }
    for (a, &v) in acc.iter_mut().zip(tail.iter()) {
        let p = v.power();
        let p = if p.finite() { p } else { T::zero() };
        *a = if p > *a { p } else { *a };
    }
    acc.iter()
        .fold(T::zero(), |m, &a| if a > m { a } else { m })
}

/// Ratio `p / max` in the precision of the input, as `f32`.
#[derive(Copy, Clone)]
struct Ratio<T> {
    max: T,
    inv: T,
    use_inv: bool,
}

impl<T: NormFloat> Ratio<T> {
    fn new(max: T) -> Self {
        let inv = T::one() / max;
        Ratio {
            max,
            inv,
            // A subnormal peak has no finite reciprocal.
            use_inv: max > T::zero() && inv.finite(),
        }
    }

    #[inline(always)]
    fn of(self, p: T) -> f32 {
        if self.use_inv {
            (p * self.inv).as_()
        } else {
            (p / self.max).as_()
        }
    }
}

/// Draw the first input row at the bottom. Each worker reuses its own scratch space.
fn map_rows<P: Sync, O: Send, C: Send>(
    src: &[P],
    out: &mut [O],
    width: usize,
    init: impl Fn() -> C + Send + Sync,
    map: impl Fn(&[P], &mut [O], &mut C) + Send + Sync,
) {
    #[cfg(feature = "parallel")]
    if let Some(pool) = crate::worker_pool(src.len(), 64 * 1024) {
        out.tb_par_chunks_exact_mut(width)
            .for_each_enumerated_with_context(&pool, init, |i, scratch, dst| {
                let end = src.len() - i * width;
                map(&src[end - width..end], dst, scratch);
            });
        return;
    }
    let mut scratch = init();
    for (src_row, dst_row) in src.chunks_exact(width).zip(out.rchunks_exact_mut(width)) {
        map(src_row, dst_row, &mut scratch);
    }
}

#[inline(always)]
fn map_cells<T: NormFloat, P: PowerCell<T>, O: UnitSink, F: Fn(T) -> f32 + Sync>(
    src: &[P],
    out: &mut [O],
    width: usize,
    f: F,
) {
    map_rows(src, out, width, || (), |src, dst, _| map_row(src, dst, &f));
}

// Kept out of line: inlined into `map_rows`, LLVM loses that the rows do not overlap (the
// output walks backwards) and runs the scalar fallback of the vectorized loop.
#[inline(never)]
fn map_row<T: NormFloat, P: PowerCell<T>, O: UnitSink, F: Fn(T) -> f32>(
    src: &[P],
    dst: &mut [O],
    f: &F,
) {
    for (&v, d) in src.iter().zip(dst.iter_mut()) {
        *d = O::from_unit(unit(f(v.power())));
    }
}

/// Normalizes a frame of `width` columns to `[0, 1]`, flipping it vertically.
pub(crate) fn normalize<T: NormFloat, P: PowerCell<T>, O: UnitSink>(
    src: &[P],
    normalizer: Normalizer,
    width: usize,
) -> Result<Vec<O>, SpectrographError> {
    validate_normalizer(normalizer)?;
    let mut out = try_vec![O::default(); src.len()];
    if src.is_empty() || width == 0 {
        return Ok(out);
    }

    match normalizer {
        Normalizer::Power => {
            let r = Ratio::new(finite_max(src));
            map_cells(src, &mut out, width, |p| r.of(p));
        }
        // sqrt(p / max p) = |x| / max |x|: PowerSqrt and Magnitude are the same mapping.
        Normalizer::Magnitude | Normalizer::PowerSqrt => {
            let r = Ratio::new(finite_max(src));
            map_cells(src, &mut out, width, |p| r.of(p).sqrt());
        }
        Normalizer::DecibelsDb { floor_db } => {
            // 10 log10(p / max p), mapped from [floor_db, 0] to [0, 1]. Cells below the floor
            // (and NaN) skip the logarithm and are drawn as 0.
            let r = Ratio::new(finite_max(src));
            let ratio_floor = 10f32.powf(floor_db / 10.0);
            let scale = -10.0 / floor_db;
            map_cells(src, &mut out, width, |p| {
                let x = r.of(p);
                if x > ratio_floor {
                    fmla(scale, f_log10f(x), 1.0)
                } else {
                    0.0
                }
            });
        }
        Normalizer::LogMagnitude => {
            // log1p(p) / log1p(max p)
            let lmax = finite_max(src).log1p();
            let r = Ratio::new(lmax);
            map_cells(src, &mut out, width, |p| r.of(p.log1p()));
        }
        Normalizer::MeanNormalized => {
            // p / mean p, with the mean over the finite cells.
            let mut sum = 0f64;
            let mut count = 0usize;
            for &v in src.iter() {
                let p = v.power();
                if p.finite() {
                    let p: f64 = p.as_();
                    sum += p;
                    count += 1;
                }
            }
            let mean = if count > 0 { sum / count as f64 } else { 0. };
            let inv = 1. / mean;
            if mean > 0. && inv.is_finite() {
                map_cells(src, &mut out, width, |p: T| {
                    let p: f64 = p.as_();
                    (p * inv) as f32
                });
            } else {
                map_cells(src, &mut out, width, |p: T| {
                    let p: f64 = p.as_();
                    (p / mean) as f32
                });
            }
        }
        Normalizer::LocalMax { radius } => {
            local_max(src, &mut out, width, radius);
        }
        Normalizer::Tanh { gain } => {
            let inv_tanh_gain = 1.0 / f_tanhf(gain);
            map_cells(src, &mut out, width, |p| {
                let p: f32 = p.as_();
                f_tanhf(p * gain) * inv_tanh_gain
            });
        }
    }
    Ok(out)
}

/// Each cell divided by the largest cell within `radius` columns of it in the same row.
fn local_max<T: NormFloat, P: PowerCell<T>, O: UnitSink>(
    src: &[P],
    out: &mut [O],
    width: usize,
    radius: usize,
) {
    let r = Ratio::new(finite_max(src));
    // A window wider than the row covers the whole row.
    let rad = radius.min(width);
    let window = 2 * rad + 1;
    let len = width + 2 * rad;
    // Row padded with `rad` zeros on each side; powers are >= 0, so zeros never win the max.
    // van Herk / Gil-Werman: prefix and suffix maxima within blocks of `window` cells.
    map_rows(
        src,
        out,
        width,
        || std::array::from_fn(|_| vec![0f32; len]),
        |src_row, dst_row, [padded, prefix, suffix]: &mut [_; 3]| {
            for (&v, dst) in src_row.iter().zip(padded[rad..rad + width].iter_mut()) {
                *dst = unit(r.of(v.power()));
            }
            for (block, (pre, suf)) in padded
                .chunks(window)
                .zip(prefix.chunks_mut(window).zip(suffix.chunks_mut(window)))
            {
                let mut m = 0f32;
                for (&x, d) in block.iter().zip(pre.iter_mut()) {
                    m = m.max(x);
                    *d = m;
                }
                let mut m = 0f32;
                for (&x, d) in block.iter().zip(suf.iter_mut()).rev() {
                    m = m.max(x);
                    *d = m;
                }
            }
            // The window of column j is padded[j..j + window].
            for (j, dst) in dst_row.iter_mut().enumerate() {
                let wmax = suffix[j].max(prefix[j + window - 1]);
                let x = padded[rad + j];
                *dst = O::from_unit(if wmax > 0.0 { unit(x / wmax) } else { 0.0 });
            }
        },
    );
}

/*
 * // Copyright (c) Radzivon Bartoshyk 02/2026. All rights reserved.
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
#![doc = include_str!("../README.md")]
#![allow(clippy::excessive_precision, clippy::manual_clamp)]
use num_traits::real::Real;
use num_traits::{AsPrimitive, MulAdd, Num, Zero};
use pic_scale::{ImageSize, Resampling, ResamplingFunction, Scaler, ThreadingPolicy};
use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub};
use std::sync::Arc;

mod cache;
mod colormap;
mod err;
mod mla;
mod normalizer;
mod spectrograph;
#[cfg(test)]
mod tests;

pub use colormap::Colormap;

/// Floating point type of a frame (`f32` or `f64`).
pub trait SpectroSample:
    MulAdd<Self, Output = Self>
    + AddAssign
    + MulAssign
    + 'static
    + Copy
    + Clone
    + Send
    + Sync
    + Num
    + Default
    + Neg<Output = Self>
    + Add<Self, Output = Self>
    + Mul<Self, Output = Self>
    + Div<Self, Output = Self>
    + Sub<Self, Output = Self>
    + Debug
    + Display
    + Zero
    + PartialOrd
    + AsPrimitive<f32>
    + Real
{
}

impl SpectroSample for f32 {}
impl SpectroSample for f64 {}

/// Configuration for spectrograph/scalogram rendering.
///
/// Controls output dimensions, color mapping, normalization, and interpolation
/// quality. Pass this to the renderer to produce a final image.
#[derive(Clone)]
pub struct SpectrographOptions {
    /// Width of the output image in pixels.
    pub out_width: usize,
    /// Height of the output image in pixels.
    pub out_height: usize,
    /// Colormap applied to normalized magnitude values.
    pub colormap: Colormap,
    /// Strategy used to normalize raw magnitude data before colormapping.
    pub normalizer: Normalizer,
    /// Interpolation algorithm used when resampling the spectrograph data
    /// to the output dimensions.
    pub interpolator: Interpolator,
    /// Precomputed resampling plans from [`create_context`], reused across calls.
    ///
    /// Its sizes must match the frame and the output, or the renderer returns an error. The
    /// resampling filter is the one the context was created with; `interpolator` then only
    /// selects between the 12-bit and the `f32` resampling path.
    pub context: Option<Arc<SpectrographContext>>,
}

/// Resampling plans for one frame size and one output size, see [`create_context`].
#[derive(Clone)]
pub struct SpectrographContext {
    scaler: Arc<Resampling<u16, 1>>,
    scaler_accurate: Arc<Resampling<f32, 1>>,
}

impl SpectrographContext {
    /// Frame size (width, height) the plans were made for.
    pub fn source_size(&self) -> ImageSize {
        self.scaler.source_size()
    }

    /// Output image size the plans were made for.
    pub fn target_size(&self) -> ImageSize {
        self.scaler.target_size()
    }
}

/// Maps the power `p = |X|²` of each cell (`v²` for real frames) to `[0, 1]` before coloring.
///
/// `max p` and `mean p` are taken over the finite cells of the whole frame, and ratios are
/// formed in the precision of the frame, so `Power`, `Magnitude`, `PowerSqrt`, `DecibelsDb`,
/// `MeanNormalized` and `LocalMax` give the same image whatever the overall scale of the data.
/// `LogMagnitude` and `Tanh` depend on the absolute scale by design. A NaN cell is drawn as 0,
/// an infinite one as 1.
#[derive(Debug, Default, PartialOrd, PartialEq, Copy, Clone)]
pub enum Normalizer {
    /// `p / max p`.
    #[default]
    Power,
    /// `|X| / max |X|`, i.e. `sqrt(p / max p)`.
    Magnitude,
    /// `10 log10(p / max p)`, mapped linearly from `[floor_db, 0]` dB to `[0, 1]`
    /// (the peak of the frame is 0 dB, as librosa's `power_to_db(ref=np.max)`).
    DecibelsDb {
        /// Lowest level shown, in dB below the peak, e.g. `-80.0`. Must be finite and
        /// negative. Cells below it are drawn as 0.
        floor_db: f32,
    },
    /// `sqrt(p) / sqrt(max p)`, which is the same mapping as [`Normalizer::Magnitude`].
    PowerSqrt,
    /// `log1p(p) / log1p(max p)`: logarithmic for `p` well above 1, close to
    /// [`Normalizer::Power`] for `p` well below 1.
    LogMagnitude,
    /// `p / mean p`, with the mean over the whole frame, clipped at 1: every cell at or above
    /// the mean power is drawn at full scale.
    MeanNormalized,
    /// Each cell divided by the largest cell within `radius` cells of it along its row (the
    /// same frequency over neighboring frames). Makes quiet features visible that global
    /// normalization would crush.
    LocalMax {
        /// Half-window size, in cells.
        radius: usize,
    },
    /// Soft clipping: `tanh(gain · p) / tanh(gain)`, clipped to `[0, 1]`. This uses the
    /// absolute power: `p = 1` maps to 1, so choose `gain` for the scale of the data.
    Tanh {
        /// Must be finite and non-zero.
        gain: f32,
    },
}

/// Interpolation algorithm used when resampling spectrograph/scalogram data.
///
/// CWT scalograms contain continuous, smooth energy distributions across time-frequency space.
/// Higher quality filters better preserve ridge continuity and avoid ringing artifacts
/// along frequency ridges, at the cost of increased computation.
///
/// `Fast` resamples 12-bit integers. Complex frames resample in `f32` with `HighQuality` and
/// `SuperHighQuality`; real frames only with `SuperHighQuality`.
#[derive(Debug, Default, Copy, Clone, Ord, PartialOrd, Eq, PartialEq, Hash)]
pub enum Interpolator {
    /// Mitchell-Netravalli — balanced quality and performance, recommended for
    /// most scalogram and spectrogram renders.
    #[default]
    Fast,
    /// Lanczos3 — sharper rendering for dense source frames.
    HighQuality,
    /// Lanczos4 — high-fidelity rendering for large upscale ratios.
    SuperHighQuality,
}

// Bound the number of workers per render, including the calling thread.
const MAX_THREADS: usize = 8;

fn worker_count(cells: usize, cells_per_worker: usize) -> usize {
    let n = cells / cells_per_worker;
    if !cfg!(feature = "parallel") || cfg!(target_family = "wasm") || n < 2 {
        return 1;
    }
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    n.min(available).min(MAX_THREADS)
}

#[cfg(feature = "parallel")]
fn worker_pool(cells: usize, cells_per_worker: usize) -> Option<novtb::ThreadPool> {
    let n = worker_count(cells, cells_per_worker);
    (n > 1).then(|| novtb::ThreadPool::new(n))
}

impl Interpolator {
    fn scaler(self, src: ImageSize, dst: ImageSize) -> Scaler {
        let filter = match self {
            Interpolator::Fast => ResamplingFunction::MitchellNetravalli,
            Interpolator::HighQuality => ResamplingFunction::Lanczos3,
            Interpolator::SuperHighQuality => ResamplingFunction::Lanczos4,
        };
        let mut scaler = Scaler::new(filter).set_multi_step_upsampling(true);
        // Parallel two-axis filters materialize an intermediate image. Keep streaming
        // when the axes scale in opposite directions, where that image can be huge.
        if (src.width <= dst.width && src.height <= dst.height)
            || (src.width >= dst.width && src.height >= dst.height)
        {
            let n = worker_count(dst.width.saturating_mul(dst.height), 128 * 1024);
            if n > 1 {
                scaler.set_threading_policy(ThreadingPolicy::Fixed(n));
            }
        }
        scaler
    }
}

/// Plans the resampling from a `in_width` × `in_height` frame to an `out_width` × `out_height`
/// image once, for [`SpectrographOptions::context`].
pub fn create_context(
    interpolator: Interpolator,
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
) -> Result<SpectrographContext, SpectrographError> {
    let src = ImageSize::new(in_width, in_height);
    let dst = ImageSize::new(out_width, out_height);
    let resizer = interpolator.scaler(src, dst);
    let plan = resizer
        .plan_planar_resampling16(src, dst, 12)
        .map_err(|x| SpectrographError::Generic(x.to_string()))?;
    let plan2 = resizer
        .plan_planar_resampling_f32(src, dst)
        .map_err(|x| SpectrographError::Generic(x.to_string()))?;
    Ok(SpectrographContext {
        scaler: plan,
        scaler_accurate: plan2,
    })
}

/// A time-frequency frame: `height` rows of `width` cells, row after row.
///
/// Each row is one frequency bin (or one wavelet scale) over time; each column is one frame
/// (or one sample) in time. Row 0 is drawn at the **bottom** of the image, so an STFT with
/// row 0 at DC is drawn with low frequencies at the bottom. A frame whose row 0 is the highest
/// frequency, such as a CWT with ascending scales, is drawn upside down unless its rows are
/// reversed first.
pub struct SpectrographFrame<'a, T: ToOwned>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    /// The cells, `width * height` of them, row after row.
    pub data: std::borrow::Cow<'a, [T]>,
    /// Number of columns (time frames).
    pub width: usize,
    /// Number of rows (frequency bins or scales).
    pub height: usize,
}

pub use crate::err::SpectrographError;
pub use spectrograph::{
    rgb_real_spectrograph_f32, rgb_real_spectrograph_f64, rgb_spectrograph_f32,
    rgb_spectrograph_f64, rgba_real_spectrograph_f32, rgba_real_spectrograph_f64,
    rgba_spectrograph_f32, rgba_spectrograph_f64,
};

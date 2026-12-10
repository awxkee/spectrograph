/*
 * // Copyright (c) Radzivon Bartoshyk 3/2026. All rights reserved.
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

use crate::Colormap;
use crate::spectrograph::ColormapHandle;
use std::sync::OnceLock;

/// Entries of the LUT used for 12-bit resampled values: index `i` holds the color at `i / 4095`.
pub(crate) const LUT12_SIZE: usize = 4096;
/// Entries of the LUT used for `f32` resampled values: index `i` holds the color at `i / 8192`.
pub(crate) const LUT_F32_STEPS: usize = 8192;
pub(crate) const LUT_F32_SIZE: usize = LUT_F32_STEPS + 1;

/// Color packed as little-endian `[r, g, b, 255]`.
fn pack(rgb: [u8; 3]) -> u32 {
    u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 255])
}

fn build<const SIZE: usize>(colormap: Colormap) -> Box<[u32; SIZE]> {
    let (r_slice, g_slice, b_slice) = colormap.colorset();
    let handle = ColormapHandle {
        r_slice,
        g_slice,
        b_slice,
        cap: r_slice.len() as f32 - 1.,
    };
    let mut lut = Box::new([0u32; SIZE]);
    let scale = 1. / (SIZE - 1) as f32;
    for (i, dst) in lut.iter_mut().enumerate() {
        *dst = pack(handle.interpolate(i as f32 * scale));
    }
    lut
}

macro_rules! cached_lut {
    ($colormap:expr, $size:expr) => {{
        macro_rules! cell {
            ($variant:expr) => {{
                static CELL: OnceLock<Box<[u32; $size]>> = OnceLock::new();
                CELL.get_or_init(|| build::<{ $size }>($variant))
            }};
        }
        match $colormap {
            Colormap::Inferno => cell!(Colormap::Inferno),
            Colormap::Magma => cell!(Colormap::Magma),
            Colormap::Plasma => cell!(Colormap::Plasma),
            Colormap::Viridis => cell!(Colormap::Viridis),
            Colormap::Turbo => cell!(Colormap::Turbo),
            Colormap::Jet => cell!(Colormap::Jet),
            Colormap::Cividis => cell!(Colormap::Cividis),
            Colormap::Ocean => cell!(Colormap::Ocean),
            Colormap::Pink => cell!(Colormap::Pink),
            Colormap::Spring => cell!(Colormap::Spring),
            Colormap::Summer => cell!(Colormap::Summer),
            Colormap::Twilight => cell!(Colormap::Twilight),
            Colormap::TwilightShifted => cell!(Colormap::TwilightShifted),
            Colormap::Winter => cell!(Colormap::Winter),
            Colormap::Hot => cell!(Colormap::Hot),
            Colormap::Cool => cell!(Colormap::Cool),
            Colormap::Grays => cell!(Colormap::Grays),
            Colormap::CoolWarm => cell!(Colormap::CoolWarm),
            Colormap::Spectral => cell!(Colormap::Spectral),
            Colormap::Copper => cell!(Colormap::Copper),
            Colormap::Bone => cell!(Colormap::Bone),
            Colormap::Hsv => cell!(Colormap::Hsv),
            Colormap::Afmhot => cell!(Colormap::Afmhot),
            Colormap::Rdbu => cell!(Colormap::Rdbu),
            Colormap::Cubehelix => cell!(Colormap::Cubehelix),
            Colormap::Gnuplot2 => cell!(Colormap::Gnuplot2),
            Colormap::Terrain => cell!(Colormap::Terrain),
        }
    }};
}

/// LUT for 12-bit values, built once per colormap.
pub(crate) fn colormap_lut_12bit(colormap: Colormap) -> &'static [u32; LUT12_SIZE] {
    cached_lut!(colormap, LUT12_SIZE)
}

/// LUT for `f32` values in `[0, 1]`, built once per colormap.
pub(crate) fn colormap_lut_f32(colormap: Colormap) -> &'static [u32; LUT_F32_SIZE] {
    cached_lut!(colormap, LUT_F32_SIZE)
}

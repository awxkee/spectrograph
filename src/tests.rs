//! Regression tests. References are computed independently in `f64` from the definitions in
//! the docs of [`Normalizer`], and colors are matplotlib's.
use crate::cache::{colormap_lut_12bit, colormap_lut_f32};
use crate::spectrograph::ColormapHandle;
use crate::*;
use num_complex::Complex;
use std::borrow::Cow;

fn options(
    w: usize,
    h: usize,
    normalizer: Normalizer,
    interpolator: Interpolator,
) -> SpectrographOptions {
    SpectrographOptions {
        out_width: w,
        out_height: h,
        colormap: Colormap::Grays,
        normalizer,
        interpolator,
        context: None,
    }
}

/// Renders at the frame size with `Grays` and returns the red channel (gray level) per pixel.
fn gray_c64(data: &[Complex<f64>], w: usize, h: usize, n: Normalizer, i: Interpolator) -> Vec<u8> {
    let frame = SpectrographFrame {
        data: Cow::Borrowed(data),
        width: w,
        height: h,
    };
    let rgb = rgb_spectrograph_f64(&frame, options(w, h, n, i)).unwrap();
    rgb.as_chunks::<3>().0.iter().map(|p| p[0]).collect()
}

fn gray_c32(data: &[Complex<f32>], w: usize, h: usize, n: Normalizer, i: Interpolator) -> Vec<u8> {
    let frame = SpectrographFrame {
        data: Cow::Borrowed(data),
        width: w,
        height: h,
    };
    let rgb = rgb_spectrograph_f32(&frame, options(w, h, n, i)).unwrap();
    rgb.as_chunks::<3>().0.iter().map(|p| p[0]).collect()
}

fn gray_r32(data: &[f32], w: usize, h: usize, n: Normalizer, i: Interpolator) -> Vec<u8> {
    let frame = SpectrographFrame {
        data: Cow::Borrowed(data),
        width: w,
        height: h,
    };
    let rgb = rgb_real_spectrograph_f32(&frame, options(w, h, n, i)).unwrap();
    rgb.as_chunks::<3>().0.iter().map(|p| p[0]).collect()
}

fn gray_r64(data: &[f64], w: usize, h: usize, n: Normalizer, i: Interpolator) -> Vec<u8> {
    let frame = SpectrographFrame {
        data: Cow::Borrowed(data),
        width: w,
        height: h,
    };
    let rgb = rgb_real_spectrograph_f64(&frame, options(w, h, n, i)).unwrap();
    rgb.as_chunks::<3>().0.iter().map(|p| p[0]).collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Complex cells with magnitudes spread log-uniformly over `decades` decades below 1.
fn random_frame(w: usize, h: usize, decades: f64, seed: u64) -> Vec<Complex<f64>> {
    let mut rng = Rng(seed);
    (0..w * h)
        .map(|_| {
            let m = 10f64.powf(-decades * rng.next());
            let a = rng.next() * std::f64::consts::TAU;
            Complex::new(m * a.cos(), m * a.sin())
        })
        .collect()
}

/// Reference mapping to [0, 1] in f64, image rows top to bottom (input row 0 at the bottom).
fn reference(data: &[Complex<f64>], w: usize, h: usize, n: Normalizer) -> Vec<f64> {
    let p: Vec<f64> = data.iter().map(|z| z.norm_sqr()).collect();
    let max = p.iter().cloned().fold(0., f64::max);
    let mean = p.iter().sum::<f64>() / p.len() as f64;
    let mut out = vec![0.; p.len()];
    for row in 0..h {
        for col in 0..w {
            let v = p[row * w + col];
            let x = match n {
                Normalizer::Power => v / max,
                Normalizer::Magnitude | Normalizer::PowerSqrt => (v / max).sqrt(),
                Normalizer::DecibelsDb { floor_db } => {
                    let db = 10. * (v / max).log10();
                    (db - floor_db as f64) / -(floor_db as f64)
                }
                Normalizer::LogMagnitude => v.ln_1p() / max.ln_1p(),
                Normalizer::MeanNormalized => v / mean,
                Normalizer::LocalMax { radius } => {
                    let lo = col.saturating_sub(radius);
                    let hi = col.saturating_add(radius).saturating_add(1).min(w);
                    let m = p[row * w + lo..row * w + hi]
                        .iter()
                        .cloned()
                        .fold(0., f64::max);
                    v / m
                }
                Normalizer::Tanh { gain } => (v * gain as f64).tanh() / (gain as f64).tanh(),
            };
            out[(h - 1 - row) * w + col] = x.clamp(0., 1.);
        }
    }
    out
}

/// Expected gray level: the normalized value is stored with `levels` steps, then colored.
fn expected_gray(x: f64, levels: f64) -> u8 {
    ((x * levels + 0.5).floor() / levels * 255. + 0.5).floor() as u8
}

const ALL_NORMALIZERS: [Normalizer; 8] = [
    Normalizer::Power,
    Normalizer::Magnitude,
    Normalizer::PowerSqrt,
    Normalizer::DecibelsDb { floor_db: -70.0 },
    Normalizer::LogMagnitude,
    Normalizer::MeanNormalized,
    Normalizer::LocalMax { radius: 3 },
    Normalizer::Tanh { gain: 2e7 },
];

#[test]
fn normalizers_match_reference() {
    // Odd width exercises the per-pixel tail of the RGB writer.
    let (w, h) = (37, 23);
    let data = random_frame(w, h, 8., 0x9e37_79b9_7f4a_7c15);
    for n in ALL_NORMALIZERS {
        let r = reference(&data, w, h, n);
        for (interp, levels) in [
            (Interpolator::Fast, 4095.),
            (Interpolator::HighQuality, 8192.),
        ] {
            let got = gray_c64(&data, w, h, n, interp);
            for (k, (&g, &x)) in got.iter().zip(r.iter()).enumerate() {
                assert_eq!(
                    g,
                    expected_gray(x, levels),
                    "{n:?} {interp:?} pixel {k}, x = {x}"
                );
            }
        }
    }
}

#[test]
fn colormap_interpolates_between_entries() {
    // Before: the upper neighbor was ceil(floor(x)) = floor(x), so every color was the table
    // entry below x. A gray ramp came out one level dark at half the pixels.
    let w = 4096;
    let data: Vec<Complex<f32>> = (0..w)
        .map(|k| Complex::new((k as f32 / (w - 1) as f32).sqrt(), 0.))
        .collect();
    for interp in [Interpolator::Fast, Interpolator::HighQuality] {
        let got = gray_c32(&data, w, 1, Normalizer::Power, interp);
        let mut off = 0;
        for (k, &g) in got.iter().enumerate() {
            let exact = (k as f64 / (w - 1) as f64 * 255.).round() as i32;
            let d = (g as i32 - exact).abs();
            assert!(d <= 1, "{interp:?} pixel {k}: {g} vs {exact}");
            off += (d != 0) as usize;
        }
        // 12-bit values land on the gray table exactly; the 8192-step f32 LUT rounds a few.
        let allowed = if interp == Interpolator::Fast {
            0
        } else {
            w / 100
        };
        assert!(off <= allowed, "{interp:?}: {off} pixels off by one");
    }
    // Winter has 11 entries: x = 0.15 lies halfway between entries 1 and 2.
    let (r, g, b) = Colormap::Winter.colorset();
    let handle = ColormapHandle {
        r_slice: r,
        g_slice: g,
        b_slice: b,
        cap: r.len() as f32 - 1.,
    };
    assert_eq!(handle.interpolate(0.15), [0, 38, 236]); // matplotlib: (0, 38.25, 235.875)
    assert_eq!(handle.interpolate(0.), [0, 0, 255]);
    assert_eq!(handle.interpolate(1.), [0, 255, 128]);
}

fn lut_color(c: Colormap, x: f64) -> [u8; 3] {
    let lut = colormap_lut_f32(c);
    let i = (x * (lut.len() - 1) as f64).round() as usize;
    let b = lut[i].to_le_bytes();
    [b[0], b[1], b[2]]
}

fn assert_close(got: [u8; 3], want: [u8; 3], what: &str) {
    for k in 0..3 {
        assert!(
            (got[k] as i32 - want[k] as i32).abs() <= 1,
            "{what}: {got:?} vs matplotlib {want:?}"
        );
    }
}

#[test]
fn colormaps_match_matplotlib() {
    // Values from matplotlib 3.11 (`cmap.resampled(2**20)(x) * 255`).
    // Ocean: green is |3x - 1| / 2, was 0 below x = 1/3 (black instead of dark green).
    assert_close(lut_color(Colormap::Ocean, 0.), [0, 128, 0], "ocean(0)");
    assert_close(lut_color(Colormap::Ocean, 0.25), [0, 32, 64], "ocean(0.25)");
    assert_close(lut_color(Colormap::Ocean, 1.), [255, 255, 255], "ocean(1)");
    // Pink: was 30 levels off at 0 (red 0 instead of 30).
    assert_close(lut_color(Colormap::Pink, 0.), [30, 0, 0], "pink(0)");
    assert_close(lut_color(Colormap::Pink, 0.5), [208, 171, 147], "pink(0.5)");
    assert_close(lut_color(Colormap::Pink, 1.), [255, 255, 255], "pink(1)");
    // Jet: was 33 levels off at 0.875.
    assert_close(lut_color(Colormap::Jet, 0.), [0, 0, 128], "jet(0)");
    assert_close(
        lut_color(Colormap::Jet, 0.375),
        [21, 255, 226],
        "jet(0.375)",
    );
    assert_close(lut_color(Colormap::Jet, 0.875), [255, 33, 0], "jet(0.875)");
    assert_close(lut_color(Colormap::Jet, 1.), [128, 0, 0], "jet(1)");
    assert_close(lut_color(Colormap::Viridis, 0.), [68, 1, 84], "viridis(0)");
    assert_close(
        lut_color(Colormap::Viridis, 0.5),
        [33, 145, 140],
        "viridis(0.5)",
    );
    assert_close(
        lut_color(Colormap::Viridis, 1.),
        [253, 231, 37],
        "viridis(1)",
    );
    // The 12-bit LUT has the same ends.
    for c in [Colormap::Ocean, Colormap::Jet, Colormap::Turbo] {
        let lut = colormap_lut_12bit(c);
        assert_eq!(lut[0], colormap_lut_f32(c)[0]);
        assert_eq!(
            lut[lut.len() - 1],
            colormap_lut_f32(c)[colormap_lut_f32(c).len() - 1]
        );
    }
}

#[test]
fn tanh_fast_path_is_not_black() {
    // Before: the Fast path of complex frames wrote into a shadowed buffer and returned zeros.
    let (w, h) = (8, 4);
    let data: Vec<Complex<f32>> = (0..w * h)
        .map(|k| Complex::new(k as f32 * 0.05, 0.))
        .collect();
    let real: Vec<f32> = data.iter().map(|c| c.re).collect();
    let n = Normalizer::Tanh { gain: 3.0 };
    let fast = gray_c32(&data, w, h, n, Interpolator::Fast);
    let hq = gray_c32(&data, w, h, n, Interpolator::HighQuality);
    let real_fast = gray_r32(&real, w, h, n, Interpolator::Fast);
    assert!(fast.iter().any(|&g| g > 0));
    assert_eq!(fast, real_fast);
    for (a, b) in fast.iter().zip(hq.iter()) {
        assert!((*a as i32 - *b as i32).abs() <= 1);
    }
}

#[test]
fn image_does_not_depend_on_data_scale() {
    // Before: f64 power was rounded to f32 before division by the peak (black or white images
    // at 1e-30 and 1e25), and dB, MeanNormalized and LocalMax had absolute 1e-10 floors
    // (black images for powers below 1e-10).
    let (w, h) = (16, 6);
    let base = random_frame(w, h, 4., 7);
    for n in [
        Normalizer::Power,
        Normalizer::Magnitude,
        Normalizer::PowerSqrt,
        Normalizer::DecibelsDb { floor_db: -60.0 },
        Normalizer::MeanNormalized,
        Normalizer::LocalMax { radius: 2 },
    ] {
        for interp in [Interpolator::Fast, Interpolator::HighQuality] {
            let unit_scale = gray_c64(&base, w, h, n, interp);
            assert!(unit_scale.iter().any(|&g| g > 0) && unit_scale.iter().any(|&g| g < 255));
            // Real frames resample in f32 only with SuperHighQuality, so compare them to themselves.
            let base_real: Vec<f64> = base.iter().map(|z| z.norm()).collect();
            let unit_scale_real = gray_r64(&base_real, w, h, n, interp);
            // Powers stay above the f64 subnormal range (1e-308) and below overflow.
            for scale in [1e-140, 1e-30, 1e-6, 1e3, 1e25, 1e140] {
                let scaled: Vec<Complex<f64>> = base.iter().map(|z| z * scale).collect();
                assert_eq!(
                    gray_c64(&scaled, w, h, n, interp),
                    unit_scale,
                    "{n:?} {interp:?} scale {scale}"
                );
                let real: Vec<f64> = base.iter().map(|z| z.norm() * scale).collect();
                assert_eq!(
                    gray_r64(&real, w, h, n, interp),
                    unit_scale_real,
                    "real {n:?} {interp:?} scale {scale}"
                );
            }
            // f32 frames with amplitudes around 1e-6 (power 1e-12).
            let small: Vec<Complex<f32>> = base
                .iter()
                .map(|z| Complex::new((z.re * 1e-6) as f32, (z.im * 1e-6) as f32))
                .collect();
            let got = gray_c32(&small, w, h, n, interp);
            for (a, b) in got.iter().zip(unit_scale.iter()) {
                assert!((*a as i32 - *b as i32).abs() <= 1, "f32 {n:?} {interp:?}");
            }
        }
    }
}

#[test]
fn decibels_are_relative_to_the_peak_for_complex_frames() {
    // Before: complex frames used 0 dB = power 1 (an STFT with |X| > 1 rendered white), real
    // frames used 0 dB = the peak.
    let (w, h) = (5, 1);
    let mags = [1000., 100., 10., 1., 0.001];
    let data: Vec<Complex<f32>> = mags.iter().map(|&m| Complex::new(0., m)).collect();
    let real: Vec<f32> = mags.to_vec();
    let n = Normalizer::DecibelsDb { floor_db: -60.0 };
    let c = gray_c32(&data, w, h, n, Interpolator::Fast);
    // 0, -20, -40, -60, -120 dB below the peak.
    assert_eq!(c, vec![255, 170, 85, 0, 0]);
    assert_eq!(gray_r32(&real, w, h, n, Interpolator::Fast), c);
    assert_eq!(gray_c32(&data, w, h, n, Interpolator::HighQuality), c);
}

#[test]
fn local_max_stays_within_its_row() {
    // Before: the window ran over the flattened image, so the first cells of a row were
    // divided by the last cells of the previous one.
    let (w, h) = (4, 2);
    let data: Vec<Complex<f32>> = (1..=8).map(|k| Complex::new(k as f32, 0.)).collect();
    let got = gray_c32(
        &data,
        w,
        h,
        Normalizer::LocalMax { radius: 1 },
        Interpolator::Fast,
    );
    // Bottom image row is input row 0: powers 1 4 9 16 -> 1/4, 4/9, 9/16, 16/16
    // (the first cell was 1/64 = 4 before).
    assert_eq!(&got[4..], &[64, 113, 143, 255]);
    // Top image row is input row 1: powers 25 36 49 64 -> 25/36, 36/49, 49/64, 64/64.
    assert_eq!(&got[..4], &[177, 187, 195, 255]);
    // Any radius, including one wider than the row, is accepted.
    for radius in [0, 1, 3, 4, 1000, usize::MAX] {
        let n = Normalizer::LocalMax { radius };
        let data = random_frame(9, 3, 3., radius as u64 ^ 5);
        let r = reference(&data, 9, 3, n);
        let got = gray_c64(&data, 9, 3, n, Interpolator::Fast);
        for (&g, &x) in got.iter().zip(r.iter()) {
            assert_eq!(g, expected_gray(x, 4095.), "radius {radius}");
        }
    }
}

#[test]
fn non_finite_cells() {
    // Before: a single +inf cell made the whole image black, NaN was black on the Fast path
    // and white on the f32 path, and NaN made MeanNormalized black everywhere.
    let (w, h) = (4, 2);
    let finite: Vec<f32> = (1..=8).map(|p| (p as f32).sqrt()).collect();
    for n in [
        Normalizer::Power,
        Normalizer::DecibelsDb { floor_db: -60.0 },
        Normalizer::MeanNormalized,
    ] {
        let clean = gray_r32(&finite, w, h, n, Interpolator::Fast);
        for (bad, want) in [
            (f32::NAN, 0u8),
            (f32::INFINITY, 255),
            (f32::NEG_INFINITY, 255),
        ] {
            let mut data = finite.clone();
            data[0] = bad;
            let cdata: Vec<Complex<f32>> = data.iter().map(|&v| Complex::new(v, 0.)).collect();
            for interp in [
                Interpolator::Fast,
                Interpolator::HighQuality,
                Interpolator::SuperHighQuality,
            ] {
                for got in [
                    gray_r32(&data, w, h, n, interp),
                    gray_c32(&cdata, w, h, n, interp),
                ] {
                    // Input cell 0 is drawn at the start of the bottom row.
                    assert_eq!(got[4], want, "{bad} {n:?} {interp:?}");
                    if n != Normalizer::MeanNormalized {
                        assert_eq!(&got[..4], &clean[..4], "{bad} {n:?} {interp:?}");
                        assert_eq!(&got[5..], &clean[5..], "{bad} {n:?} {interp:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_parameters_are_errors() {
    let data = [Complex::new(1f32, 0.); 4];
    let frame = SpectrographFrame {
        data: Cow::Borrowed(&data[..]),
        width: 2,
        height: 2,
    };
    for n in [
        Normalizer::DecibelsDb { floor_db: 0.0 },
        Normalizer::DecibelsDb { floor_db: 20.0 },
        Normalizer::DecibelsDb { floor_db: f32::NAN },
        Normalizer::DecibelsDb {
            floor_db: f32::NEG_INFINITY,
        },
        Normalizer::Tanh { gain: 0.0 },
        Normalizer::Tanh {
            gain: f32::INFINITY,
        },
    ] {
        let r = rgb_spectrograph_f32(&frame, options(4, 4, n, Interpolator::Fast));
        assert!(
            matches!(r, Err(SpectrographError::InvalidNormalizer(_))),
            "{n:?}"
        );
    }
    // Zero-sized output and frame.
    for (ow, oh) in [(0, 4), (4, 0)] {
        let r = rgb_spectrograph_f32(
            &frame,
            options(ow, oh, Normalizer::Power, Interpolator::Fast),
        );
        assert!(matches!(r, Err(SpectrographError::ZeroBaseSized)));
    }
    let empty: Vec<Complex<f32>> = Vec::new();
    let r = rgb_spectrograph_f32(
        &SpectrographFrame {
            data: Cow::Borrowed(&empty[..]),
            width: 0,
            height: 3,
        },
        options(4, 4, Normalizer::Power, Interpolator::Fast),
    );
    assert!(matches!(r, Err(SpectrographError::ZeroBaseSized)));
    // Mismatched length and overflowing sizes.
    let r = rgb_spectrograph_f32(
        &SpectrographFrame {
            data: Cow::Borrowed(&data[..]),
            width: 3,
            height: 2,
        },
        options(4, 4, Normalizer::Power, Interpolator::Fast),
    );
    assert!(matches!(r, Err(SpectrographError::InvalidFrameSize(6, 4))));
    let r = rgb_spectrograph_f32(
        &frame,
        options(usize::MAX / 2, 3, Normalizer::Power, Interpolator::Fast),
    );
    assert!(matches!(r, Err(SpectrographError::PointerOverflow)));
}

#[test]
fn rgba_matches_rgb_and_upscales() {
    let (w, h) = (13, 7);
    let data = random_frame(w, h, 3., 11);
    let data32: Vec<Complex<f32>> = data
        .iter()
        .map(|z| Complex::new(z.re as f32, z.im as f32))
        .collect();
    let frame = SpectrographFrame {
        data: Cow::Borrowed(&data32[..]),
        width: w,
        height: h,
    };
    for interp in [
        Interpolator::Fast,
        Interpolator::HighQuality,
        Interpolator::SuperHighQuality,
    ] {
        for (ow, oh) in [(w, h), (101, 37), (5, 3), (769, 513)] {
            let mut o = options(ow, oh, Normalizer::Magnitude, interp);
            o.colormap = Colormap::Turbo;
            let rgb = rgb_spectrograph_f32(&frame, o.clone()).unwrap();
            let ctx = std::sync::Arc::new(create_context(interp, w, h, ow, oh).unwrap());
            o.context = Some(ctx);
            let rgba = rgba_spectrograph_f32(&frame, o).unwrap();
            assert_eq!(rgb.len(), ow * oh * 3);
            assert_eq!(rgba.len(), ow * oh * 4);
            for (a, b) in rgba
                .as_chunks::<4>()
                .0
                .iter()
                .zip(rgb.as_chunks::<3>().0.iter())
            {
                assert_eq!(&a[..3], b);
                assert_eq!(a[3], 255);
            }
        }
    }
}

#[test]
fn context_of_wrong_size_is_rejected() {
    let data = [Complex::new(1f32, 0.); 6];
    let frame = SpectrographFrame {
        data: Cow::Borrowed(&data[..]),
        width: 3,
        height: 2,
    };
    let mut o = options(10, 10, Normalizer::Power, Interpolator::Fast);
    o.context = Some(std::sync::Arc::new(
        create_context(Interpolator::Fast, 2, 3, 10, 10).unwrap(),
    ));
    assert!(matches!(
        rgb_spectrograph_f32(&frame, o),
        Err(SpectrographError::Generic(_))
    ));

    // A native-size render skips resampling but still has to check both sizes.
    for interp in [Interpolator::Fast, Interpolator::HighQuality] {
        for (w, h, ow, oh) in [(2, 3, 3, 2), (3, 2, 2, 3)] {
            let mut o = options(3, 2, Normalizer::Power, interp);
            o.context = Some(create_context(interp, w, h, ow, oh).unwrap().into());
            assert!(matches!(
                rgb_spectrograph_f32(&frame, o),
                Err(SpectrographError::Generic(_))
            ));
        }
    }
}

#[test]
fn large_render_matches_repeated_rows() {
    // Cross all the parallel thresholds and end with a partial RGB group.
    let (w, h) = (769, 513);
    let mut rows: Vec<_> = (0..3 * w)
        .map(|i| Complex::new((i % 67) as f32 / 67., (i % 17) as f32 / 17.))
        .collect();
    rows[0].re = f32::NAN;
    rows[w].im = f32::INFINITY;
    // Only the final row contains the finite peak.
    rows[3 * w - 1].re = 4.;
    let mut data = rows[..2 * w].repeat(h / 2);
    data.extend_from_slice(&rows[2 * w..]);
    for interp in [Interpolator::Fast, Interpolator::HighQuality] {
        for n in [
            Normalizer::Power,
            Normalizer::DecibelsDb { floor_db: -80. },
            Normalizer::LocalMax { radius: 7 },
        ] {
            let small = gray_c32(&rows, w, 3, n, interp);
            let large = gray_c32(&data, w, h, n, interp);
            let mut expected = small[..w].to_vec();
            expected.extend_from_slice(&small[w..].repeat(h / 2));
            assert!(large == expected, "{interp:?} {n:?}");
        }
    }
}

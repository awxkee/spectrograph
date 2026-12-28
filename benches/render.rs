//! End-to-end rendering with a warmed colormap and a reusable resize plan.
use num_complex::Complex;
use spectrograph::{
    Colormap, Interpolator, Normalizer, SpectrographFrame, SpectrographOptions, create_context,
    rgb_spectrograph_f32,
};
use std::borrow::Cow;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn median_time(render: impl Fn() -> Vec<u8>) -> Duration {
    black_box(render());
    let mut times = [Duration::ZERO; 9];
    for time in &mut times {
        let start = Instant::now();
        let mut count = 0;
        while start.elapsed() < Duration::from_millis(25) || count == 0 {
            black_box(render());
            count += 1;
        }
        *time = start.elapsed() / count;
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn main() {
    for (width, height, out_width, out_height) in [
        (64, 33, 640, 360),
        (1024, 513, 1024, 513),
        (768, 513, 1920, 1080),
        (2048, 1025, 768, 384),
    ] {
        // Deterministic complex coefficients spanning roughly 80 dB.
        let mut state = 21u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1 << 24) as f32
        };
        let data: Vec<_> = (0..width * height)
            .map(|_| {
                let m = 10f32.powf(-4. * random());
                Complex::new(m * (2. * random() - 1.), m * (2. * random() - 1.))
            })
            .collect();
        let frame = SpectrographFrame {
            data: Cow::Borrowed(&data),
            width,
            height,
        };
        for interpolator in [Interpolator::Fast, Interpolator::HighQuality] {
            let plan = create_context(interpolator, width, height, out_width, out_height).unwrap();
            let mut options = SpectrographOptions {
                out_width,
                out_height,
                colormap: Colormap::Inferno,
                normalizer: Normalizer::Power,
                interpolator,
                context: Some(plan.into()),
            };
            for normalizer in [Normalizer::Power, Normalizer::DecibelsDb { floor_db: -80. }] {
                options.normalizer = normalizer;
                let time = median_time(|| {
                    rgb_spectrograph_f32(black_box(&frame), options.clone()).unwrap()
                });
                println!(
                    "{width}x{height} -> {out_width}x{out_height}  {interpolator:?}  {normalizer:?}  {time:.2?}"
                );
            }
        }
    }
}

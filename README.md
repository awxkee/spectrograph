# spectrograph

Renders spectrograms and scalograms: a frame of complex (or real) time-frequency coefficients
is normalized, resampled to the output size and colored with a color map. The result is an RGB
or RGBA byte buffer.

# Example

```rust
use spectrograph::{
    rgb_spectrograph_f32, Colormap, Interpolator, Normalizer, SpectrographFrame,
    SpectrographOptions,
};
use num_complex::Complex;

// `height` frequency bins of `width` frames each, row after row,
// e.g. the output of an STFT or a CWT. Row 0 is drawn at the bottom.
let (width, height) = (64, 33);
let data: Vec<Complex<f32>> = (0..width * height)
    .map(|i| Complex::new(((i % width) as f32 * 0.1).sin(), 0.0))
    .collect();

let image = rgb_spectrograph_f32(
    &SpectrographFrame {
        data: std::borrow::Cow::Borrowed(&data),
        width,
        height,
    },
    SpectrographOptions {
        out_width: 640,
        out_height: 360,
        colormap: Colormap::Inferno,
        normalizer: Normalizer::DecibelsDb { floor_db: -80.0 },
        interpolator: Interpolator::Fast,
        context: None,
    },
)
.unwrap();

// RGB, 3 bytes per pixel, rows top to bottom.
assert_eq!(image.len(), 640 * 360 * 3);
```

----

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.

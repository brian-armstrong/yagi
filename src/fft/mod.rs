//! Complex and real discrete transforms, plus windowed spectral estimates.
//!
//! [`Fft`] performs unnormalized complex transforms. A forward transform
//! followed by a backward transform produces the input scaled by its length.
//! [`RealToRealFft`] provides DCT and DST variants. [`SpectralPeriodogram`]
//! accumulates windowed spectral estimates, [`SpectralWaterfall`] keeps a
//! bounded time history of them, and [`AsciiSpectrogram`] renders such an
//! estimate as a row of characters for a terminal.

extern crate rustfft;

mod ascii_spectrogram;
mod real_to_real;
mod spectral_periodogram;
mod spectral_waterfall;

pub use ascii_spectrogram::AsciiSpectrogram;
pub use real_to_real::{fft_r2r_run, RealToRealFft, RealToRealFftKind};
pub use spectral_periodogram::{SpectralPeriodogram, SPGRAM_PSD_MIN};
pub use spectral_waterfall::SpectralWaterfall;

use num_complex::Complex;
use std::sync::Arc;

/// Direction of a complex Fourier transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Direction {
    /// Forward transform, with a negative exponent.
    Forward,
    /// Backward transform, with a positive exponent and no normalization.
    Backward,
}

impl From<Direction> for rustfft::FftDirection {
    fn from(direction: Direction) -> Self {
        match direction {
            Direction::Forward => rustfft::FftDirection::Forward,
            Direction::Backward => rustfft::FftDirection::Inverse,
        }
    }
}

/// Scalar types supported by [`Fft`].
///
/// This is implemented for scalar types supported by the underlying FFT
/// implementation, including `f32` and `f64`.
pub trait FftNum: rustfft::FftNum + std::default::Default {}

impl<T: rustfft::FftNum + std::default::Default> FftNum for T {}

/// A reusable complex FFT plan with a fixed length and direction.
///
/// [`Self::run`] copies its input to the output before transforming it. Neither
/// direction applies `1 / N` normalization. Bins are in natural order: DC at
/// index zero, then increasing positive frequencies and wrapped negative
/// frequencies.
///
/// ```
/// # use yagi::fft::{Direction, Fft};
/// # use num_complex::Complex32;
/// let n = 64;
/// let forward = Fft::<f32>::new(n, Direction::Forward);
/// let inverse = Fft::<f32>::new(n, Direction::Backward);
///
/// let input: Vec<Complex32> = (0..n).map(|i| Complex32::new(i as f32, 0.0)).collect();
/// let mut spectrum = vec![Complex32::new(0.0, 0.0); n];
/// let mut roundtrip = vec![Complex32::new(0.0, 0.0); n];
/// forward.run(&input, &mut spectrum);
/// inverse.run(&spectrum, &mut roundtrip);
///
/// // Neither direction normalizes, so the round-trip is scaled by n.
/// for (x, y) in input.iter().zip(&roundtrip) {
///     assert!((x - y / n as f32).norm() < 1e-3);
/// }
/// ```
#[derive(Clone)]
pub struct Fft<T> {
    fft: Arc<dyn rustfft::Fft<T>>,
}

impl<T: FftNum> Fft<T> {
    /// Creates a complex FFT plan for `size` samples.
    ///
    /// The plan can be reused with any same-length input and output slices.
    pub fn new(size: usize, direction: Direction) -> Self {
        let mut planner = rustfft::FftPlanner::new();
        let fft = planner.plan_fft(size, direction.into());
        Self { fft }
    }

    /// Transforms `input` and writes the result to `output`.
    ///
    /// If both slices contain a multiple of the plan length, each consecutive
    /// plan-length chunk is transformed independently.
    ///
    /// # Panics
    ///
    /// Panics if the slices have different lengths, or if their common length
    /// is shorter than the plan length or is not a multiple of it.
    pub fn run(&self, input: &[Complex<T>], output: &mut [Complex<T>]) {
        output.copy_from_slice(input);
        self.fft.process(output);
    }

    /// Exchanges the two halves of `input`.
    ///
    /// For even lengths, this moves the zero-frequency bin to the midpoint.
    /// For odd lengths, it exchanges the first two `floor(n / 2)`-element halves
    /// and leaves the final element in place. DC moves to index `n / 2`, but
    /// the negative and positive frequency bins are not in sorted order. For
    /// an ordered odd-length spectrum, rotate the bins by `(n + 1) / 2`
    /// instead. Here `n` is `input.len()` and need not equal the plan length.
    pub fn shift(&self, input: &mut [Complex<T>]) {
        let n2 = input.len() / 2;
        for i in 0..n2 {
            input.swap(i, i + n2);
        }
    }
}

impl<T: FftNum> std::fmt::Debug for Fft<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Fft {{ n: {} }}", self.fft.len())
    }
}

/// Transforms one complex slice without retaining a plan.
///
/// The transform length is `input.len()`, and the transform is unnormalized.
/// Reuse [`Fft`] when transforming several
/// slices with the same length and direction.
///
/// # Panics
///
/// Panics when `output.len() != input.len()`.
pub fn fft_run<T: FftNum>(input: &[Complex<T>], output: &mut [Complex<T>], direction: Direction) {
    let fft = Fft::new(input.len(), direction);
    fft.run(input, output);
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use test_macro::autotest_annotate;

    #[test]
    #[autotest_annotate(autotest_fft_shift_4)]
    fn test_shift_4() {
        #[rustfmt::skip]
        let mut input = vec![
            Complex::new(0, 0),
            Complex::new(1, 1),
            Complex::new(2, 2),
            Complex::new(3, 3),
        ];
        #[rustfmt::skip]
        let expected = vec![
            Complex::new(2, 2),
            Complex::new(3, 3),
            Complex::new(0, 0),
            Complex::new(1, 1),
        ];
        let fft = Fft::new(4, Direction::Forward);
        fft.shift(&mut input);
        assert_eq!(input, expected);
    }

    #[test]
    #[autotest_annotate(autotest_fft_shift_8)]
    fn test_shift_8() {
        let mut input = vec![
            Complex::new(0, 0),
            Complex::new(1, 1),
            Complex::new(2, 2),
            Complex::new(3, 3),
            Complex::new(4, 4),
            Complex::new(5, 5),
            Complex::new(6, 6),
            Complex::new(7, 7),
        ];
        let expected = vec![
            Complex::new(4, 4),
            Complex::new(5, 5),
            Complex::new(6, 6),
            Complex::new(7, 7),
            Complex::new(0, 0),
            Complex::new(1, 1),
            Complex::new(2, 2),
            Complex::new(3, 3),
        ];
        let fft = Fft::new(8, Direction::Forward);
        fft.shift(&mut input);
        assert_eq!(input, expected);
    }

    #[test]
    fn test_shift_odd_prefix_and_empty() {
        let fft = Fft::new(4, Direction::Forward);
        let mut input = [
            Complex::new(0, 0),
            Complex::new(1, 0),
            Complex::new(2, 0),
            Complex::new(3, 0),
            Complex::new(4, 0),
            Complex::new(5, 0),
        ];
        fft.shift(&mut input[..5]);
        assert_eq!(input.map(|x| x.re), [2, 3, 0, 1, 4, 5]);
        fft.shift(&mut input[..0]);
    }

    fn fft_test_runner(x: &[Complex<f32>], test: &[Complex<f32>], n: usize) {
        let tol = 2e-4;

        let mut y = vec![Complex::<f32>::new(0.0, 0.0); n];
        let mut z = vec![Complex::<f32>::new(0.0, 0.0); n];

        // compute FFT
        let fft_forward = Fft::new(n, Direction::Forward);
        fft_forward.run(x, &mut y);

        // compute IFFT
        let fft_backward = Fft::new(n, Direction::Backward);
        fft_backward.run(&y, &mut z);

        // normalize inverse
        for z_i in z.iter_mut() {
            *z_i /= n as f32;
        }

        // validate results
        for i in 0..n {
            let fft_error = (y[i] - test[i]).norm();
            let ifft_error = (x[i] - z[i]).norm();
            assert_abs_diff_eq!(fft_error, 0.0, epsilon = tol);
            assert_abs_diff_eq!(ifft_error, 0.0, epsilon = tol);
        }
    }

    #[rustfmt::skip]
    include!("test_data_fft.rs");

    #[test]
    #[autotest_annotate(autotest_fft_2)]
    fn test_fft_2() {
        fft_test_runner(&FFT_TEST_X2, &FFT_TEST_Y2, 2);
    }

    #[test]
    #[autotest_annotate(autotest_fft_3)]
    fn test_fft_3() {
        fft_test_runner(&FFT_TEST_X3, &FFT_TEST_Y3, 3);
    }

    #[test]
    #[autotest_annotate(autotest_fft_4)]
    fn test_fft_4() {
        fft_test_runner(&FFT_TEST_X4, &FFT_TEST_Y4, 4);
    }

    #[test]
    #[autotest_annotate(autotest_fft_5)]
    fn test_fft_5() {
        fft_test_runner(&FFT_TEST_X5, &FFT_TEST_Y5, 5);
    }

    #[test]
    #[autotest_annotate(autotest_fft_6)]
    fn test_fft_6() {
        fft_test_runner(&FFT_TEST_X6, &FFT_TEST_Y6, 6);
    }

    #[test]
    #[autotest_annotate(autotest_fft_7)]
    fn test_fft_7() {
        fft_test_runner(&FFT_TEST_X7, &FFT_TEST_Y7, 7);
    }

    #[test]
    #[autotest_annotate(autotest_fft_8)]
    fn test_fft_8() {
        fft_test_runner(&FFT_TEST_X8, &FFT_TEST_Y8, 8);
    }

    #[test]
    #[autotest_annotate(autotest_fft_9)]
    fn test_fft_9() {
        fft_test_runner(&FFT_TEST_X9, &FFT_TEST_Y9, 9);
    }

    #[test]
    #[autotest_annotate(autotest_fft_10)]
    fn test_fft_10() {
        fft_test_runner(&FFT_TEST_X10, &FFT_TEST_Y10, 10);
    }

    #[test]
    #[autotest_annotate(autotest_fft_16)]
    fn test_fft_16() {
        fft_test_runner(&FFT_TEST_X16, &FFT_TEST_Y16, 16);
    }

    #[test]
    #[autotest_annotate(autotest_fft_17)]
    fn test_fft_17() {
        fft_test_runner(&FFT_TEST_X17, &FFT_TEST_Y17, 17);
    }

    #[test]
    #[autotest_annotate(autotest_fft_20)]
    fn test_fft_20() {
        fft_test_runner(&FFT_TEST_X20, &FFT_TEST_Y20, 20);
    }

    #[test]
    #[autotest_annotate(autotest_fft_21)]
    fn test_fft_21() {
        fft_test_runner(&FFT_TEST_X21, &FFT_TEST_Y21, 21);
    }

    #[test]
    #[autotest_annotate(autotest_fft_22)]
    fn test_fft_22() {
        fft_test_runner(&FFT_TEST_X22, &FFT_TEST_Y22, 22);
    }

    #[test]
    #[autotest_annotate(autotest_fft_24)]
    fn test_fft_24() {
        fft_test_runner(&FFT_TEST_X24, &FFT_TEST_Y24, 24);
    }

    #[test]
    #[autotest_annotate(autotest_fft_26)]
    fn test_fft_26() {
        fft_test_runner(&FFT_TEST_X26, &FFT_TEST_Y26, 26);
    }

    #[test]
    #[autotest_annotate(autotest_fft_30)]
    fn test_fft_30() {
        fft_test_runner(&FFT_TEST_X30, &FFT_TEST_Y30, 30);
    }

    #[test]
    #[autotest_annotate(autotest_fft_32)]
    fn test_fft_32() {
        fft_test_runner(&FFT_TEST_X32, &FFT_TEST_Y32, 32);
    }

    #[test]
    #[autotest_annotate(autotest_fft_35)]
    fn test_fft_35() {
        fft_test_runner(&FFT_TEST_X35, &FFT_TEST_Y35, 35);
    }

    #[test]
    #[autotest_annotate(autotest_fft_36)]
    fn test_fft_36() {
        fft_test_runner(&FFT_TEST_X36, &FFT_TEST_Y36, 36);
    }

    #[test]
    #[autotest_annotate(autotest_fft_43)]
    fn test_fft_43() {
        fft_test_runner(&FFT_TEST_X43, &FFT_TEST_Y43, 43);
    }

    #[test]
    #[autotest_annotate(autotest_fft_48)]
    fn test_fft_48() {
        fft_test_runner(&FFT_TEST_X48, &FFT_TEST_Y48, 48);
    }

    #[test]
    #[autotest_annotate(autotest_fft_63)]
    fn test_fft_63() {
        fft_test_runner(&FFT_TEST_X63, &FFT_TEST_Y63, 63);
    }

    #[test]
    #[autotest_annotate(autotest_fft_64)]
    fn test_fft_64() {
        fft_test_runner(&FFT_TEST_X64, &FFT_TEST_Y64, 64);
    }

    #[test]
    #[autotest_annotate(autotest_fft_79)]
    fn test_fft_79() {
        fft_test_runner(&FFT_TEST_X79, &FFT_TEST_Y79, 79);
    }

    #[test]
    #[autotest_annotate(autotest_fft_92)]
    fn test_fft_92() {
        fft_test_runner(&FFT_TEST_X92, &FFT_TEST_Y92, 92);
    }

    #[test]
    #[autotest_annotate(autotest_fft_96)]
    fn test_fft_96() {
        fft_test_runner(&FFT_TEST_X96, &FFT_TEST_Y96, 96);
    }

    #[test]
    #[autotest_annotate(autotest_fft_120)]
    fn test_fft_120() {
        fft_test_runner(&FFT_TEST_X120, &FFT_TEST_Y120, 120);
    }

    #[test]
    #[autotest_annotate(autotest_fft_130)]
    fn test_fft_130() {
        fft_test_runner(&FFT_TEST_X130, &FFT_TEST_Y130, 130);
    }

    #[test]
    #[autotest_annotate(autotest_fft_157)]
    fn test_fft_157() {
        fft_test_runner(&FFT_TEST_X157, &FFT_TEST_Y157, 157);
    }

    #[test]
    #[autotest_annotate(autotest_fft_192)]
    fn test_fft_192() {
        fft_test_runner(&FFT_TEST_X192, &FFT_TEST_Y192, 192);
    }

    #[test]
    #[autotest_annotate(autotest_fft_317)]
    fn test_fft_317() {
        fft_test_runner(&FFT_TEST_X317, &FFT_TEST_Y317, 317);
    }

    #[test]
    #[autotest_annotate(autotest_fft_509)]
    fn test_fft_509() {
        fft_test_runner(&FFT_TEST_X509, &FFT_TEST_Y509, 509);
    }
}

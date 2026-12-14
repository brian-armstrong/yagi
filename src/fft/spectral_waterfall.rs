//! Time-varying power spectral density estimates.

use crate::error::{Error, Result};
use crate::fft::SpectralPeriodogram;
use crate::math::WindowType;
use num_complex::Complex32;
use num_traits::Zero;
use std::ops::Mul;

/// A spectral waterfall: a bounded time history of power spectral density
/// estimates.
///
/// The waterfall feeds samples to an internal [`SpectralPeriodogram`] and
/// stores one row of [`SpectralPeriodogram::psd`] values, in dB, each time a
/// fixed number of transforms has been averaged. Rows use the periodogram's
/// bin order: for even FFT sizes, DC is at the center of the row.
///
/// The history holds at most `2 * time - 1` rows. Each row initially averages
/// one transform. When `2 * time` rows have been written, adjacent pairs of
/// rows are merged by averaging their linear power, leaving `time` rows, and
/// every later row averages twice as many transforms as before. The time
/// span covered by the history therefore grows without bound while its
/// memory stays fixed. After `k` transforms since construction or the last
/// [`Self::reset`], [`Self::num_time`] is `k >> m` for the smallest `m` such
/// that `k >> m < 2 * time`, and each row averages `2^m` transforms. Up to
/// `2^m - 1` transforms that do not yet fill a row are held in the
/// periodogram and are not visible in [`Self::psd`].
///
/// `SpectralWaterfall<Complex32>` corresponds to liquid-dsp's
/// `spwaterfallcf`, and `SpectralWaterfall<f32>` to `spwaterfallf`.
/// liquid-dsp's gnuplot file export (`export`, `set_dims`, `set_commands`)
/// is not provided; [`Self::psd`] and the getters expose the data to plot.
///
/// ```
/// # use yagi::fft::SpectralWaterfall;
/// # use num_complex::Complex32;
/// let mut waterfall = SpectralWaterfall::<Complex32>::from_nfft(64, 8).unwrap();
///
/// // A complex tone centered on bin 8 above DC.
/// for n in 0..20_000 {
///     let phase = 2.0 * std::f32::consts::PI * 8.0 * n as f32 / 64.0;
///     waterfall.push(Complex32::new(phase.cos(), phase.sin()));
/// }
///
/// let rows = waterfall.num_time();
/// assert!(rows >= 8 && rows < 16);
/// for row in waterfall.psd().chunks_exact(waterfall.fft_size()) {
///     let peak = (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
///     assert_eq!(peak, 32 + 8);
/// }
/// ```
#[derive(Debug, Clone)]
#[doc(alias = "spwaterfall")]
#[doc(alias = "spwaterfallcf")]
#[doc(alias = "spwaterfallf")]
pub struct SpectralWaterfall<T> {
    // options
    nfft: usize,                         // FFT length
    time: usize,                         // minimum time buffer
    periodogram: SpectralPeriodogram<T>, // spectral periodogram object

    // buffers
    psd: Vec<f32>,     // time/frequency buffer [2*time x nfft]
    index_time: usize, // time index for writing to buffer
    rollover: u64,     // number of transforms averaged into each row

    // parameters for display purposes only
    frequency: f32,   // center frequency [Hz]
    sample_rate: f32, // sample rate [Hz], negative when unset
}

impl<T: Copy + Default + From<f32> + Zero + Mul<Output = T>> SpectralWaterfall<T>
where
    Complex32: From<T>,
{
    /// Creates a waterfall with an explicit analysis window, hop and history
    /// length.
    ///
    /// `fft_size`, `window_type`, `window_length` and `hop_size` configure the
    /// internal periodogram as in [`SpectralPeriodogram::new`]. `time` is the
    /// minimum number of rows kept once the history has filled; at most
    /// `2 * time - 1` rows are kept. The history uses
    /// `2 * time * fft_size` values of storage.
    ///
    /// # Errors
    ///
    /// Returns an error for any periodogram configuration that
    /// [`SpectralPeriodogram::new`] rejects, when `time` is zero, or when
    /// `2 * time * fft_size` overflows `usize`.
    pub fn new(
        fft_size: usize,
        window_type: WindowType,
        window_length: usize,
        hop_size: usize,
        time: usize,
    ) -> Result<Self> {
        // validate input; the periodogram checks the transform parameters
        let periodogram = SpectralPeriodogram::new(fft_size, window_type, window_length, hop_size)?;
        if time == 0 {
            return Err(Error::Config("time must be greater than 0".into()));
        }
        let psd_len = time
            .checked_mul(2)
            .and_then(|n| n.checked_mul(fft_size))
            .ok_or_else(|| Error::Config("time buffer size overflows".into()))?;

        // the buffer is a time/frequency grid with twice 'time' rows to
        // account for log-average consolidation each time it gets filled
        let mut q = SpectralWaterfall {
            nfft: fft_size,
            time,
            periodogram,
            psd: vec![0.0; psd_len],
            index_time: 0,
            rollover: 1,
            frequency: 0.0,
            sample_rate: -1.0,
        };
        q.reset();
        Ok(q)
    }

    /// Creates a waterfall with a Kaiser window of `fft_size / 2` samples and
    /// a hop of `fft_size / 4` samples.
    ///
    /// # Errors
    ///
    /// Returns an error when `fft_size` is less than four or `time` is less
    /// than two, or when [`Self::new`] rejects the resulting configuration.
    pub fn from_nfft(fft_size: usize, time: usize) -> Result<Self> {
        if fft_size < 2 {
            return Err(Error::Config("fft size must be at least 2".into()));
        }
        if time < 2 {
            return Err(Error::Config("time must be at least 2".into()));
        }

        Self::new(fft_size, WindowType::Kaiser, fft_size / 2, fft_size / 4, time)
    }

    /// Clears the stored rows and the transforms not yet written to a row.
    ///
    /// The sample history of the periodogram, [`Self::num_samples_total`] and
    /// the current number of transforms per row are kept. Rows written after
    /// this call therefore keep the time resolution reached before it. Use
    /// [`Self::reset`] to return to one transform per row.
    pub fn clear(&mut self) {
        self.periodogram.clear();
        self.psd.fill(0.0);
        self.index_time = 0;
    }

    /// Returns the waterfall to its newly created state.
    ///
    /// This clears the rows, the periodogram's sample history and counters,
    /// and returns to one transform per row. The center frequency and sample
    /// rate are unchanged.
    pub fn reset(&mut self) {
        self.clear();
        self.periodogram.reset();
        self.rollover = 1;
    }

    /// Stores a center frequency in hertz.
    ///
    /// The value is only stored for display and is returned by
    /// [`Self::frequency`]. It does not affect the estimate.
    ///
    /// # Errors
    ///
    /// Returns an error when the frequency is nonfinite.
    pub fn set_freq(&mut self, freq: f32) -> Result<()> {
        if !freq.is_finite() {
            return Err(Error::Config("center frequency must be finite".into()));
        }
        self.frequency = freq;
        Ok(())
    }

    /// Stores a sample rate in samples per second.
    ///
    /// The value is only stored for display and is returned by
    /// [`Self::sample_rate`]. It does not affect the estimate.
    ///
    /// # Errors
    ///
    /// Returns an error when the rate is nonfinite, zero or negative. The
    /// stored rate is unchanged on error.
    pub fn set_rate(&mut self, rate: f32) -> Result<()> {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(Error::Config("sample rate must be greater than zero".into()));
        }
        self.sample_rate = rate;
        Ok(())
    }

    /// Returns the center frequency set by [`Self::set_freq`], or zero.
    pub fn frequency(&self) -> f32 {
        self.frequency
    }

    /// Returns the sample rate set by [`Self::set_rate`], or `None` if none
    /// has been set.
    pub fn sample_rate(&self) -> Option<f32> {
        (self.sample_rate > 0.0).then_some(self.sample_rate)
    }

    /// Returns the FFT size, which is the number of columns of [`Self::psd`].
    pub fn fft_size(&self) -> usize {
        self.nfft
    }

    /// Returns the number of rows currently stored in [`Self::psd`].
    ///
    /// The value is at most `2 * time - 1`, where `time` is the value passed
    /// at construction.
    pub fn num_time(&self) -> usize {
        self.index_time
    }

    /// Returns the number of samples in each analysis window.
    pub fn window_length(&self) -> usize {
        self.periodogram.window_length()
    }

    /// Returns the number of samples between transforms.
    pub fn hop_size(&self) -> usize {
        self.periodogram.hop_size()
    }

    /// Returns the analysis-window type.
    pub fn window_type(&self) -> WindowType {
        self.periodogram.window_type()
    }

    /// Returns the number of samples pushed since construction or the last
    /// [`Self::reset`].
    pub fn num_samples_total(&self) -> u64 {
        self.periodogram.num_samples_total()
    }

    /// Returns the stored power spectral density rows in dB.
    ///
    /// The slice holds [`Self::num_time`] rows of [`Self::fft_size`] values in
    /// row-major order, oldest row first. Each row is in the bin order of
    /// [`SpectralPeriodogram::psd`]. The slice is empty before the first row
    /// is written.
    pub fn psd(&self) -> &[f32] {
        &self.psd[..self.index_time * self.nfft]
    }

    /// Adds one sample to the analysis stream, writing a row when enough
    /// transforms have been averaged.
    pub fn push(&mut self, x: T) {
        self.periodogram.push(x);
        self.step();
    }

    /// Adds each sample of a block to the analysis stream.
    ///
    /// The result matches calling [`Self::push`] for each sample.
    pub fn write(&mut self, x: &[T]) {
        for &v in x {
            self.push(v);
        }
    }

    /// write a row from the periodogram once it has averaged 'rollover' transforms
    fn step(&mut self) {
        if self.periodogram.num_transforms() < self.rollover {
            return;
        }

        // get PSD estimate from periodogram, placing result in its row
        let row = &mut self.psd[self.index_time * self.nfft..(self.index_time + 1) * self.nfft];
        self.periodogram.read_psd(row).expect("waterfall row length equals the periodogram fft size");

        // soft reset of periodogram state and counters
        self.periodogram.clear();

        self.index_time += 1;

        // consolidate once the buffer is full
        if self.index_time == 2 * self.time {
            self.consolidate_buffer();
        }
    }

    /// merge adjacent pairs of rows by averaging their linear power
    fn consolidate_buffer(&mut self) {
        let nfft = self.nfft;
        for i in 0..self.time {
            for k in 0..nfft {
                // convert to linear, compute average, convert back to log
                let v0 = 10f32.powf(self.psd[(2 * i) * nfft + k] * 0.1);
                let v1 = 10f32.powf(self.psd[(2 * i + 1) * nfft + k] * 0.1);
                self.psd[i * nfft + k] = 10.0 * (0.5 * (v0 + v1)).log10();
            }
        }

        self.index_time = self.time;

        // reaching 2^64 transforms per row is unrealistic; saturate rather than wrap
        self.rollover = self.rollover.saturating_mul(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::SPGRAM_PSD_MIN;
    use crate::math::hamming;
    use crate::random::randnf;
    use approx::assert_abs_diff_eq;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::f32::consts::{FRAC_1_SQRT_2, PI};
    use test_macro::autotest_annotate;

    /// seeded circular complex Gaussian noise with unit variance
    fn seeded_noise(seed: u64, n: usize) -> Vec<Complex32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut normal = || {
            let u1: f32 = loop {
                let u = rng.gen::<f32>();
                if u != 0.0 {
                    break u;
                }
            };
            let u2: f32 = rng.gen();
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).sin()
        };
        (0..n).map(|_| Complex32::new(normal(), normal()) * FRAC_1_SQRT_2).collect()
    }

    /// complex exponential centered on bin `k` of an `nfft`-point transform
    fn tone(k: i32, nfft: usize, amplitude: f32, n: usize) -> Vec<Complex32> {
        (0..n)
            .map(|i| {
                let cycles = ((k as i64 * i as i64).rem_euclid(nfft as i64)) as f32 / nfft as f32;
                Complex32::from_polar(amplitude, 2.0 * PI * cycles)
            })
            .collect()
    }

    fn argmax(row: &[f32]) -> usize {
        (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap()
    }

    /// expected number of rows after `k` transforms: `k >> m` for the smallest
    /// `m` with `k >> m < 2 * time`
    fn expected_num_time(k: u64, time: usize) -> usize {
        let mut m = 0;
        while (k >> m) >= 2 * time as u64 {
            m += 1;
        }
        (k >> m) as usize
    }

    #[rustfmt::skip]
    include!("test_data_spectral_waterfall.rs");

    /// xorshift32 noise in [-0.5, 0.5) with 24-bit resolution, so every value
    /// is exactly representable and C and Rust see identical samples
    fn xorshift_uniform() -> impl FnMut() -> f32 {
        let mut s: u32 = 1;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 * (1.0 / 16777216.0) - 0.5
        }
    }

    // quarter-rate tone, exactly representable
    const ROT_RE: [f32; 4] = [1.0, 0.0, -1.0, 0.0];
    const ROT_IM: [f32; 4] = [0.0, 1.0, 0.0, -1.0];

    /// complex input of the differential test: a quarter-rate tone, a DC
    /// offset and noise, as generated by the C reference program
    fn differential_input_cf(n: usize) -> Vec<Complex32> {
        let mut u = xorshift_uniform();
        (0..n)
            .map(|i| {
                let re = 0.5 * ROT_RE[i & 3] + 0.05 + 0.25 * u();
                let im = 0.5 * ROT_IM[i & 3] + 0.25 * u();
                Complex32::new(re, im)
            })
            .collect()
    }

    /// real input of the differential test
    fn differential_input_f(n: usize) -> Vec<f32> {
        let mut u = xorshift_uniform();
        (0..n).map(|i| 0.5 * ROT_RE[i & 3] + 0.05 + 0.25 * u()).collect()
    }

    #[test]
    fn spwaterfallcf_matches_liquid_reference() {
        let mut q = SpectralWaterfall::<Complex32>::new(16, WindowType::Hamming, 12, 5, 4).unwrap();
        q.write(&differential_input_cf(400));
        assert_eq!(q.num_time(), 5);
        assert_eq!(q.psd().len(), SPWATERFALLCF_TEST_PSD.len());
        for (&a, &b) in q.psd().iter().zip(&SPWATERFALLCF_TEST_PSD) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-4);
        }
    }

    #[test]
    fn spwaterfallf_matches_liquid_reference() {
        let mut q = SpectralWaterfall::<f32>::new(16, WindowType::Hamming, 12, 5, 4).unwrap();
        q.write(&differential_input_f(400));
        assert_eq!(q.num_time(), 5);
        assert_eq!(q.psd().len(), SPWATERFALLF_TEST_PSD.len());
        for (&a, &b) in q.psd().iter().zip(&SPWATERFALLF_TEST_PSD) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-4);
        }
    }

    #[test]
    #[autotest_annotate(autotest_spwaterfall_invalid_config)]
    fn test_spwaterfall_invalid_config() {
        // default configurations
        let nfft = 1200;
        let wtype = WindowType::Hamming;
        let wlen = 800;
        let delay = 200;
        let time = 960;

        // test invalid configurations, normal construction
        assert!(SpectralWaterfall::<Complex32>::new(1, wtype, wlen, delay, time).is_err());
        assert!(SpectralWaterfall::<Complex32>::new(nfft, wtype, 0, delay, time).is_err());
        assert!(SpectralWaterfall::<Complex32>::new(nfft, wtype, nfft + 1, delay, time).is_err());
        assert!(SpectralWaterfall::<Complex32>::new(nfft, WindowType::Kbd, 801, delay, time).is_err());
        assert!(SpectralWaterfall::<Complex32>::new(nfft, wtype, wlen, 0, time).is_err());
        assert!(SpectralWaterfall::<Complex32>::new(nfft, wtype, wlen, delay, 0).is_err());

        // test invalid configurations, default construction
        assert!(SpectralWaterfall::<Complex32>::from_nfft(0, time).is_err());
        assert!(SpectralWaterfall::<Complex32>::from_nfft(nfft, 0).is_err());

        // create proper object but test invalid internal configurations
        let mut q = SpectralWaterfall::<Complex32>::from_nfft(540, 320).unwrap();
        assert!(q.set_rate(-10e6).is_err());
    }

    fn testbench_spwaterfallcf_noise(nfft: usize, window_len: usize, delay: usize, time: usize, noise_floor: f32) {
        let num_samples = 4 * nfft * time; // number of samples to generate
        let nstd = 10f32.powf(noise_floor / 20.0); // noise std. dev.
        let tol = 4.0f32; // error tolerance [dB], as in liquid-dsp

        // create spectral waterfall
        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hamming, window_len, delay, time).unwrap();

        for _ in 0..num_samples {
            q.push(Complex32::new(randnf(), randnf()) * nstd * FRAC_1_SQRT_2);
        }

        // verify number of samples processed
        assert_eq!(q.num_samples_total(), num_samples as u64);

        // compute median value; should be close to noise floor
        let time = q.num_time();
        let mut v = q.psd().to_vec();
        assert_eq!(v.len(), nfft * time);
        v.sort_by(|a, b| a.total_cmp(b));
        let median = v[nfft * time / 2];
        assert_abs_diff_eq!(median, noise_floor, epsilon = tol);
    }

    // test different transform sizes
    #[test]
    #[autotest_annotate(autotest_spwaterfallcf_noise_440)]
    fn test_spwaterfallcf_noise_440() {
        testbench_spwaterfallcf_noise(440, 320, 100, 240, -80.0);
    }

    #[test]
    #[autotest_annotate(autotest_spwaterfallcf_noise_1024)]
    fn test_spwaterfallcf_noise_1024() {
        testbench_spwaterfallcf_noise(680, 480, 150, 640, -80.0);
    }

    #[test]
    #[autotest_annotate(autotest_spwaterfallcf_noise_1200)]
    fn test_spwaterfallcf_noise_1200() {
        testbench_spwaterfallcf_noise(1200, 800, 400, 800, -80.0);
    }

    #[test]
    #[autotest_annotate(autotest_spwaterfall_operation)]
    fn test_spwaterfall_operation() {
        // create default object
        let mut q = SpectralWaterfall::<Complex32>::new(1200, WindowType::Hamming, 800, 10, 960).unwrap();
        assert_eq!(q.fft_size(), 1200);
        assert_eq!(q.num_time(), 0);
        assert_eq!(q.window_length(), 800);
        assert_eq!(q.hop_size(), 10);
        assert_eq!(q.window_type(), WindowType::Hamming);

        // push individual samples
        q.push(Complex32::new(randnf(), randnf()));
        q.push(Complex32::new(randnf(), randnf()));

        assert_eq!(q.num_samples_total(), 2);
        q.clear();
        assert_eq!(q.num_samples_total(), 2);
        q.reset();
        assert_eq!(q.num_samples_total(), 0);

        // write a block of samples
        let buf: Vec<Complex32> = (0..12).map(|_| Complex32::new(randnf(), randnf())).collect();
        q.write(&buf);
        assert_eq!(q.num_samples_total(), 12);
    }

    #[test]
    #[autotest_annotate(autotest_spwaterfall_copy)]
    fn test_spwaterfall_copy() {
        let nfft = 240; // transform size
        let time = 192; // time size
        let nstd = 0.1f32; // noise standard deviation

        // create object with irregular values
        let mut q0 = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Kaiser, 217, 137, time).unwrap();

        let num_samples = 17 * nfft * time;
        for _ in 0..num_samples {
            q0.push(0.1 + Complex32::new(randnf(), randnf()) * nstd);
        }

        // copy object and push same samples through both
        let mut q1 = q0.clone();
        for _ in 0..num_samples {
            let v = 0.1 + Complex32::new(randnf(), randnf()) * nstd;
            q0.push(v);
            q1.push(v);
        }

        // check parameters
        assert_eq!(q0.fft_size(), q1.fft_size());
        assert_eq!(q0.num_time(), q1.num_time());
        assert_eq!(q0.window_length(), q1.window_length());
        assert_eq!(q0.hop_size(), q1.hop_size());
        assert_eq!(q0.window_type(), q1.window_type());
        assert_eq!(q0.num_samples_total(), q1.num_samples_total());

        // compute power spectral density output
        let nt = q0.num_time();
        assert_eq!(q0.psd().len(), nfft * nt);
        assert_eq!(q0.psd(), q1.psd());
    }

    #[test]
    fn spwaterfall_rejects_other_invalid_configs() {
        // the default configuration needs a nonzero hop of nfft / 4
        assert!(SpectralWaterfall::<Complex32>::from_nfft(2, 4).is_err());
        assert!(SpectralWaterfall::<Complex32>::from_nfft(3, 4).is_err());
        assert!(SpectralWaterfall::<Complex32>::from_nfft(4, 4).is_ok());
        // the default configuration needs at least two rows
        assert!(SpectralWaterfall::<Complex32>::from_nfft(16, 1).is_err());
        assert!(SpectralWaterfall::<Complex32>::from_nfft(16, 2).is_ok());
        // explicit construction accepts a single row
        assert!(SpectralWaterfall::<Complex32>::new(16, WindowType::Hamming, 16, 4, 1).is_ok());
        // unknown window, and a history size that overflows
        assert!(SpectralWaterfall::<Complex32>::new(16, WindowType::Unknown, 16, 4, 4).is_err());
        assert!(SpectralWaterfall::<Complex32>::new(16, WindowType::Hamming, 16, 4, usize::MAX / 4).is_err());
    }

    #[test]
    fn spwaterfall_display_parameters() {
        let mut q = SpectralWaterfall::<f32>::from_nfft(64, 8).unwrap();
        assert_eq!(q.frequency(), 0.0);
        assert_eq!(q.sample_rate(), None);

        for rate in [0.0, -10e6, f32::NAN, f32::INFINITY] {
            assert!(q.set_rate(rate).is_err());
            assert_eq!(q.sample_rate(), None);
        }
        assert!(q.set_freq(f32::NAN).is_err());
        assert!(q.set_freq(f32::NEG_INFINITY).is_err());

        q.set_freq(100e6).unwrap();
        q.set_rate(20e6).unwrap();
        assert_eq!(q.frequency(), 100e6);
        assert_eq!(q.sample_rate(), Some(20e6));

        // display parameters survive reset and do not affect the estimate
        q.reset();
        assert_eq!(q.frequency(), 100e6);
        assert_eq!(q.sample_rate(), Some(20e6));
    }

    #[test]
    fn spwaterfall_silence_reads_floor() {
        let nfft = 32;
        let time = 4;
        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hann, 24, 8, time).unwrap();
        assert!(q.psd().is_empty());

        // before the first consolidation each row averages one transform
        q.write(&vec![Complex32::zero(); 8 * (2 * time - 1)]);
        assert_eq!(q.num_time(), 2 * time - 1);
        let floor = 10.0 * SPGRAM_PSD_MIN.log10();
        assert!(q.psd().iter().all(|&v| v == floor));

        // the next row triggers consolidation; equal rows average to themselves
        q.write(&[Complex32::zero(); 8]);
        assert_eq!(q.num_time(), time);
        for &v in q.psd() {
            assert_abs_diff_eq!(v, floor, epsilon = 1e-4);
        }

        // later rows average two transforms, so the floor is divided by two
        q.write(&[Complex32::zero(); 16]);
        assert_eq!(q.num_time(), time + 1);
        let floor2 = 10.0 * (SPGRAM_PSD_MIN / 2.0).log10();
        for &v in &q.psd()[time * nfft..] {
            assert_eq!(v, floor2);
        }
    }

    #[test]
    fn spwaterfall_tone_bin_location() {
        let nfft = 64;
        for k in [5, -7, 0, 31, -32] {
            let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hann, 48, 16, 6).unwrap();
            q.write(&tone(k, nfft, 1.0, 10_000));
            assert!(q.num_time() >= 6);
            let expected = (nfft as i32 / 2 + k) as usize;
            for row in q.psd().chunks_exact(nfft) {
                assert_eq!(argmax(row), expected, "tone at bin {}", k);
            }
        }
    }

    #[test]
    fn spwaterfallf_real_tone_bins() {
        let nfft = 64;
        let k = 6;
        let mut q = SpectralWaterfall::<f32>::new(nfft, WindowType::BlackmanHarris4, 64, 32, 5).unwrap();
        let x: Vec<f32> = (0..8000).map(|i| (2.0 * PI * ((k * i) % nfft) as f32 / nfft as f32).cos()).collect();
        q.write(&x);
        assert!(q.num_time() >= 5);
        for row in q.psd().chunks_exact(nfft).skip(1) {
            let (lo, hi) = (nfft / 2 - k, nfft / 2 + k);
            assert_abs_diff_eq!(row[lo], row[hi], epsilon = 0.01);
            for (i, &v) in row.iter().enumerate() {
                if i != lo && i != hi {
                    assert!(v < row[hi], "bin {} is not below the tone", i);
                }
            }
        }
    }

    #[test]
    fn spwaterfall_multiple_tones() {
        let nfft = 64;
        let n = 6000;
        let strong = tone(5, nfft, 1.0, n);
        let weak = tone(-11, nfft, 0.1, n);
        let x: Vec<Complex32> = strong.iter().zip(&weak).map(|(a, b)| a + b).collect();

        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::BlackmanHarris4, 64, 32, 4).unwrap();
        q.write(&x);
        assert!(q.num_time() >= 4);
        let (b_strong, b_weak) = (nfft / 2 + 5, nfft / 2 - 11);
        // skip the first row, whose transform includes zero-valued history
        for row in q.psd().chunks_exact(nfft).skip(1) {
            assert_eq!(argmax(row), b_strong);
            // a 20 dB amplitude ratio between bin-centered tones
            assert_abs_diff_eq!(row[b_strong] - row[b_weak], 20.0, epsilon = 0.05);
            for (i, &v) in row.iter().enumerate() {
                if (i as i32 - b_strong as i32).abs() > 3 && (i as i32 - b_weak as i32).abs() > 3 {
                    assert!(v < row[b_strong] - 60.0, "leakage at bin {}", i);
                }
            }
        }
    }

    #[test]
    fn spwaterfall_impulse_row_alignment() {
        // window length equals hop, so sample n contributes only to row n / nfft
        let nfft = 64;
        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hamming, nfft, nfft, 32).unwrap();
        let mut x = vec![Complex32::zero(); 10 * nfft];
        let offset = 20;
        x[3 * nfft + offset] = Complex32::new(1.0, 0.0);
        q.write(&x);
        assert_eq!(q.num_time(), 10);

        // the impulse is weighted by the unit-energy window at its position
        let w: Vec<f32> = (0..nfft).map(|i| hamming(i, nfft).unwrap()).collect();
        let energy: f32 = w.iter().map(|v| v * v).sum();
        let expected = 10.0 * (w[offset] * w[offset] / energy).log10();

        let floor = 10.0 * SPGRAM_PSD_MIN.log10();
        for (r, row) in q.psd().chunks_exact(nfft).enumerate() {
            for &v in row {
                if r == 3 {
                    assert_abs_diff_eq!(v, expected, epsilon = 1e-3);
                } else {
                    assert_eq!(v, floor);
                }
            }
        }
    }

    #[test]
    fn spwaterfall_seeded_noise_level() {
        let nfft = 128;
        let noise_floor = -30.0f32;
        let nstd = 10f32.powf(noise_floor / 20.0);
        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hamming, 96, 32, 16).unwrap();
        let x: Vec<Complex32> = seeded_noise(1, 8 * 16 * nfft).iter().map(|v| v * nstd).collect();
        q.write(&x);
        assert!(q.num_time() >= 16);

        // consolidation averages linear power, so the mean linear power over
        // all cells estimates the noise power
        let psd = q.psd();
        let mean = psd.iter().map(|&v| 10f32.powf(v / 10.0)).sum::<f32>() / psd.len() as f32;
        assert_abs_diff_eq!(10.0 * mean.log10(), noise_floor, epsilon = 0.25);
    }

    #[test]
    fn spwaterfall_time_dimension_closed_form() {
        let nfft = 8;
        let delay = 3;
        for time in [1, 2, 3, 5] {
            let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hamming, 8, delay, time).unwrap();
            let x = seeded_noise(2, 3000);
            for (n, &v) in x.iter().enumerate() {
                q.push(v);
                let k = ((n + 1) / delay) as u64;
                assert_eq!(q.num_time(), expected_num_time(k, time), "time {} after {} samples", time, n + 1);
                assert!(q.num_time() < 2 * time);
                assert_eq!(q.psd().len(), q.num_time() * nfft);
            }
        }
    }

    #[test]
    fn spwaterfall_consolidation_matches_reference() {
        // after k transforms each row averages 2^m transforms; a periodogram
        // cleared every 2^m transforms gives the same rows up to rounding
        let nfft = 32;
        let delay = 8;
        let time = 4;
        let x = seeded_noise(3, delay * 200);

        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hann, 32, delay, time).unwrap();
        q.write(&x);
        // 200 transforms: 200 >> 5 = 6 rows of 32 transforms
        assert_eq!(q.num_time(), 6);

        let mut reference = SpectralPeriodogram::<Complex32>::new(nfft, WindowType::Hann, 32, delay).unwrap();
        let mut rows = Vec::new();
        for &v in &x {
            reference.push(v);
            if reference.num_transforms() == 32 {
                rows.extend(reference.psd());
                reference.clear();
            }
        }
        assert_eq!(rows.len(), q.psd().len());
        for (&a, &b) in q.psd().iter().zip(&rows) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-3);
        }
    }

    #[test]
    fn spwaterfall_clear_keeps_resolution() {
        let nfft = 16;
        let delay = 4;
        let time = 2;
        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hamming, 16, delay, time).unwrap();
        // four transforms fill the buffer, leaving two rows of two transforms
        assert_eq!(q.rollover, 1);
        q.write(&seeded_noise(4, 4 * delay));
        assert_eq!(q.num_time(), 2);
        assert_eq!(q.rollover, 2);

        // after clear, a row still needs two transforms
        q.clear();
        assert_eq!(q.rollover, 2);
        assert_eq!(q.num_time(), 0);
        assert!(q.psd().is_empty());
        q.write(&seeded_noise(5, delay));
        assert_eq!(q.num_time(), 0);
        q.write(&seeded_noise(6, delay));
        assert_eq!(q.num_time(), 1);
        assert_eq!(q.num_samples_total(), 6 * delay as u64);

        // after reset, one transform writes a row again
        q.reset();
        assert_eq!(q.rollover, 1);
        assert_eq!(q.num_time(), 0);
        q.write(&seeded_noise(7, delay));
        assert_eq!(q.num_time(), 1);
        assert_eq!(q.num_samples_total(), delay as u64);
    }

    #[test]
    fn spwaterfall_repeated_resets() {
        let x = seeded_noise(8, 5000);
        let mut fresh = SpectralWaterfall::<Complex32>::new(64, WindowType::Kaiser, 40, 24, 5).unwrap();
        fresh.write(&x);

        let mut q = SpectralWaterfall::<Complex32>::new(64, WindowType::Kaiser, 40, 24, 5).unwrap();
        for cycle in 0..3 {
            q.write(&seeded_noise(100 + cycle, 777 * (cycle as usize + 1)));
            q.reset();
            assert_eq!(q.num_time(), 0);
            assert_eq!(q.num_samples_total(), 0);
            q.write(&x);
            assert_eq!(q.num_time(), fresh.num_time());
            assert_eq!(q.num_samples_total(), fresh.num_samples_total());
            assert_eq!(q.psd(), fresh.psd());
            q.reset();
        }
    }

    #[test]
    fn spwaterfall_long_stream_bounded() {
        let nfft = 16;
        let time = 4;
        let mut q = SpectralWaterfall::<Complex32>::new(nfft, WindowType::Hamming, 16, 4, time).unwrap();
        let block = seeded_noise(9, 1000);
        for b in 0..400 {
            q.write(&block);
            if b > 0 {
                assert!(q.num_time() >= time && q.num_time() < 2 * time);
            }
            assert_eq!(q.psd().len(), q.num_time() * nfft);
            assert_eq!(q.psd.len(), 2 * time * nfft);
        }
        assert_eq!(q.num_samples_total(), 400_000);
        // 100000 transforms: 100000 >> 14 = 6 rows of 16384 transforms
        assert_eq!(q.num_time(), expected_num_time(100_000, time));
        assert_eq!(q.num_time(), 6);
        assert_eq!(q.rollover, 1 << 14);
        assert!(q.psd().iter().all(|v| v.is_finite()));
    }
}

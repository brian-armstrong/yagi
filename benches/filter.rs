//! Filter and resampler benchmarks, mirroring liquid-dsp's
//! `src/filter/bench/{firfilt,iirfilt,resamp,rresamp}_crcf_benchmark.c`.
//!
//! All objects filter complex samples with real coefficients (liquid `crcf`).
//! Streaming filters process a block of `BLOCK` samples per iteration, one
//! sample per call as in liquid, so throughput is in input samples. The
//! resamplers run one liquid "trial" (one block call) per iteration.

use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex32;
use rand::{rngs::StdRng, Rng, SeedableRng};
use yagi::filter::{
    ArbitraryResampler, FirFilter, IirBandType, IirFilter, IirFilterShape, IirFormat, RationalResampler,
};

const BLOCK: usize = 64;

fn complex(rng: &mut StdRng, n: usize) -> Vec<Complex32> {
    (0..n).map(|_| Complex32::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect()
}

fn firfilt(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(0);
    let x = complex(&mut rng, BLOCK);
    let mut group = c.benchmark_group("firfilt_crcf");
    group.throughput(Throughput::Elements(BLOCK as u64));
    for n in [4, 8, 16, 32, 64] {
        let h: Vec<f32> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let mut q = FirFilter::<Complex32, f32>::new(&h).unwrap();
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| {
                for &xi in &x {
                    black_box(q.execute_one(black_box(xi)));
                }
            })
        });
    }
    group.finish();
}

fn iirfilt(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(1);
    let x = complex(&mut rng, BLOCK);
    for (name, format) in
        [("iirfilt_crcf", IirFormat::TransferFunction), ("iirfilt_crcf_sos", IirFormat::SecondOrderSections)]
    {
        let mut group = c.benchmark_group(name);
        group.throughput(Throughput::Elements(BLOCK as u64));
        for order in [4, 8, 16, 32, 64] {
            // Butterworth low-pass, fc = 0.2, as in liquid. High-order transfer
            // functions are numerically unstable and their outputs can diverge
            // to inf/NaN; as in liquid, they are timed regardless.
            let mut q = IirFilter::<Complex32, f32>::new_prototype(
                IirFilterShape::Butter,
                IirBandType::Lowpass,
                format,
                order,
                0.2,
                0.0,
                0.1,
                60.0,
            )
            .unwrap();
            group.bench_function(BenchmarkId::from_parameter(order), |b| {
                b.iter(|| {
                    for &xi in &x {
                        black_box(q.execute(black_box(xi)));
                    }
                })
            });
        }
        group.finish();
    }

    let mut group = c.benchmark_group("iirfilt_crcf_dcblock");
    group.throughput(Throughput::Elements(BLOCK as u64));
    let mut q = IirFilter::<Complex32, f32>::new_dc_blocker(0.1).unwrap();
    group.bench_function("0.1", |b| {
        b.iter(|| {
            for &xi in &x {
                black_box(q.execute(black_box(xi)));
            }
        })
    });
    group.finish();
}

// liquid sweeps P = 17 with Q = 1, 2, 4, ..., 256. As in liquid, the two
// groups run inverse rates: resamp turns 17 inputs into about Q outputs and
// rresamp turns Q inputs into 17 outputs, so elements/s are not comparable
// between them.
const RESAMP_Q: [usize; 5] = [1, 4, 16, 64, 256];

fn resamp(c: &mut Criterion) {
    // One trial: 17 input samples through an arbitrary resampler at rate
    // Q/17 * sqrt(3301/3302); m = 12, bw = 0.45, As = 60 dB, 64 filters.
    let p = 17;
    let x: Vec<Complex32> = (0..p).map(|i| Complex32::new(if i % 7 != 0 { 1.0 } else { -1.0 }, 0.0)).collect();
    let mut group = c.benchmark_group("resamp_crcf_p17");
    group.throughput(Throughput::Elements(p as u64));
    for q_factor in RESAMP_Q {
        let rate = q_factor as f32 / p as f32 * (3301.0f32 / 3302.0).sqrt();
        let mut q = ArbitraryResampler::<Complex32, f32>::new(rate, 12, 0.45, 60.0, 64).unwrap();
        let mut y = vec![Complex32::new(0.0, 0.0); 4 * q_factor + 4];
        group.bench_function(BenchmarkId::from_parameter(q_factor), |b| {
            b.iter(|| black_box(q.execute_block(black_box(&x), &mut y).unwrap()))
        });
    }
    group.finish();
}

fn rresamp(c: &mut Criterion) {
    // One trial: interpolate by P = 17 and decimate by Q, consuming Q input
    // samples and producing 17 outputs; Kaiser design, m = 12, bw = 0.45,
    // As = 60 dB.
    let p = 17;
    let mut rng = StdRng::seed_from_u64(2);
    let mut group = c.benchmark_group("rresamp_crcf_p17");
    for q_factor in RESAMP_Q {
        let mut q = RationalResampler::<Complex32, f32>::new_kaiser(p, q_factor, 12, 0.45, 60.0).unwrap();
        let x = complex(&mut rng, q_factor);
        let mut y = vec![Complex32::new(0.0, 0.0); p];
        group.throughput(Throughput::Elements(q_factor as u64));
        group.bench_function(BenchmarkId::from_parameter(q_factor), |b| {
            b.iter(|| {
                q.execute(black_box(&x), &mut y).unwrap();
                black_box(&y);
            })
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = firfilt, iirfilt, resamp, rresamp
}
criterion_main!(benches);

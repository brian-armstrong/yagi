//! Dot product benchmarks, mirroring liquid-dsp's
//! `src/dotprod/bench/{dotprod_rrrf,dotprod_crcf,dotprod_cccf,sumsqf,sumsqcf}_benchmark.c`.
//!
//! One iteration is one dot product (or sum of squares) of length `n`, the
//! same unit as a liquid "trial". Throughput is reported in elements (`n`).

use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex32;
use rand::{rngs::StdRng, Rng, SeedableRng};
use yagi::dotprod::{sumsqcf, sumsqf, DotProduct};

// liquid sweeps n = 4, 16, 64, 256 for every dot product type.
const LENGTHS: [usize; 4] = [4, 16, 64, 256];

fn real(rng: &mut StdRng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect()
}

fn complex(rng: &mut StdRng, n: usize) -> Vec<Complex32> {
    (0..n).map(|_| Complex32::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect()
}

fn dotprod(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(0);

    let mut group = c.benchmark_group("dotprod_rrrf");
    for n in LENGTHS {
        // liquid uses all-ones vectors for rrrf
        let dp = DotProduct::<f32, f32>::new(&vec![1.0; n]).unwrap();
        let x = vec![1.0f32; n];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| b.iter(|| dp.execute(black_box(&x))));
    }
    group.finish();

    let mut group = c.benchmark_group("dotprod_crcf");
    for n in LENGTHS {
        let dp = DotProduct::<Complex32, f32>::new(&real(&mut rng, n)).unwrap();
        let x = complex(&mut rng, n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| b.iter(|| dp.execute(black_box(&x))));
    }
    group.finish();

    let mut group = c.benchmark_group("dotprod_cccf");
    for n in LENGTHS {
        let dp = DotProduct::<Complex32, Complex32>::new(&complex(&mut rng, n)).unwrap();
        let x = complex(&mut rng, n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| b.iter(|| dp.execute(black_box(&x))));
    }
    group.finish();
}

fn sumsq(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(1);

    let mut group = c.benchmark_group("sumsqf");
    for n in LENGTHS {
        let x = real(&mut rng, n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| b.iter(|| sumsqf(black_box(&x))));
    }
    group.finish();

    let mut group = c.benchmark_group("sumsqcf");
    for n in LENGTHS {
        let x = complex(&mut rng, n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| b.iter(|| sumsqcf(black_box(&x))));
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = dotprod, sumsq
}
criterion_main!(benches);

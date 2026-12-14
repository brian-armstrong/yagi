//! Oscillator benchmarks, mirroring liquid-dsp's
//! `src/nco/bench/{nco,vco}_benchmark.c`.
//!
//! In liquid 1.6.0 both benchmarks time the same code: `nco_crcf_sincos`
//! reads the nearest entry of a 1024-point sine table whether the object was
//! created as `LIQUID_NCO` or `LIQUID_VCO`. That corresponds to
//! [`NcoBackend::LookupTable`]. [`NcoBackend::Direct`] and
//! [`NcoBackend::InterpolatedLookupTable`] have no liquid 1.6.0 counterpart.
//! Each iteration processes `BLOCK` samples, so throughput is in samples. As
//! in liquid, the frequency is 0.1 rad/sample and the mixer input is all
//! zeros.

use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex32;
use yagi::nco::{Nco, NcoBackend};

const BLOCK: usize = 16;

const BACKENDS: [(&str, NcoBackend); 3] = [
    ("table", NcoBackend::LookupTable),
    ("direct", NcoBackend::Direct),
    ("interp", NcoBackend::InterpolatedLookupTable),
];

fn new_nco(backend: NcoBackend) -> Nco {
    let mut q = Nco::new(backend);
    q.set_phase(0.0);
    q.set_frequency(0.1);
    q
}

fn sincos(c: &mut Criterion) {
    let mut group = c.benchmark_group("nco_sincos");
    group.throughput(Throughput::Elements(BLOCK as u64));
    for (name, backend) in BACKENDS {
        let mut q = new_nco(backend);
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| {
                for _ in 0..BLOCK {
                    black_box(q.sin_cos());
                    q.step();
                }
            })
        });
    }
    group.finish();
}

fn mix_up(c: &mut Criterion) {
    let x = [Complex32::new(0.0, 0.0); BLOCK];
    let mut group = c.benchmark_group("nco_mix_up");
    group.throughput(Throughput::Elements(BLOCK as u64));
    for (name, backend) in BACKENDS {
        let mut q = new_nco(backend);
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| {
                for &xi in &x {
                    black_box(q.mix_up(black_box(xi)));
                    q.step();
                }
            })
        });
    }
    group.finish();
}

fn mix_block_up(c: &mut Criterion) {
    let x = [Complex32::new(0.0, 0.0); BLOCK];
    let mut y = [Complex32::new(0.0, 0.0); BLOCK];
    let mut group = c.benchmark_group("nco_mix_block_up");
    group.throughput(Throughput::Elements(BLOCK as u64));
    for (name, backend) in BACKENDS {
        let mut q = new_nco(backend);
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| {
                q.mix_block_up(black_box(&x), &mut y).unwrap();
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
    targets = sincos, mix_up, mix_block_up
}
criterion_main!(benches);

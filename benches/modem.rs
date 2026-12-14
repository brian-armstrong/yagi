//! Linear modem benchmarks, mirroring liquid-dsp's
//! `src/modem/bench/modem_{modulate,demodulate,demodsoft}_benchmark.c`.
//!
//! Each iteration modulates or demodulates `NUM_SYMBOLS` symbols, so
//! throughput is in symbols. As in liquid, modulation always maps symbol 0
//! and demodulation uses the fixed points `0.07 i exp(j 2 pi 0.1 i)`.

use std::f32::consts::PI;
use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex32;
use yagi::modem::{Modem, ModulationScheme};

const NUM_SYMBOLS: usize = 20;

// A representative subset of liquid's 42 schemes.
const SCHEMES: [ModulationScheme; 10] = [
    ModulationScheme::Bpsk,
    ModulationScheme::Qpsk,
    ModulationScheme::Psk8,
    ModulationScheme::Dpsk4,
    ModulationScheme::Ask4,
    ModulationScheme::Qam16,
    ModulationScheme::Qam64,
    ModulationScheme::Qam256,
    ModulationScheme::Apsk32,
    ModulationScheme::Arb64Opt,
];

fn demod_input() -> Vec<Complex32> {
    (0..NUM_SYMBOLS)
        .map(|i| 0.07 * i as f32 * Complex32::from_polar(1.0, 2.0 * PI * 0.1 * i as f32))
        .collect()
}

fn modulate(c: &mut Criterion) {
    let mut group = c.benchmark_group("modem_modulate");
    group.throughput(Throughput::Elements(NUM_SYMBOLS as u64));
    for scheme in SCHEMES {
        let mut q = Modem::new(scheme).unwrap();
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| {
                for _ in 0..NUM_SYMBOLS {
                    black_box(q.modulate(black_box(0)).unwrap());
                }
            })
        });
    }
    group.finish();
}

fn demodulate(c: &mut Criterion) {
    let x = demod_input();
    let mut group = c.benchmark_group("modem_demodulate");
    group.throughput(Throughput::Elements(NUM_SYMBOLS as u64));
    for scheme in SCHEMES {
        let mut q = Modem::new(scheme).unwrap();
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| {
                for &xi in &x {
                    black_box(q.demodulate(black_box(xi)).unwrap());
                }
            })
        });
    }
    group.finish();
}

fn demodulate_soft(c: &mut Criterion) {
    let x = demod_input();
    let mut group = c.benchmark_group("modem_demodsoft");
    group.throughput(Throughput::Elements(NUM_SYMBOLS as u64));
    for scheme in SCHEMES {
        let mut q = Modem::new(scheme).unwrap();
        let mut soft_bits = vec![0u8; q.bps()];
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| {
                for &xi in &x {
                    black_box(q.demodulate_soft(black_box(xi), &mut soft_bits).unwrap());
                }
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
    targets = modulate, demodulate, demodulate_soft
}
criterion_main!(benches);

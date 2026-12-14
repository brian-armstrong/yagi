//! FFT benchmarks, mirroring liquid-dsp's `src/fft/bench/fft_*_benchmark.c`.
//!
//! One iteration is one forward transform of `n` samples, the same unit as a
//! liquid "trial". Throughput is reported in samples (`n` per transform).

use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num_complex::Complex32;
use rand::{rngs::StdRng, Rng, SeedableRng};
use yagi::fft::{Direction, Fft};

// Subsets of liquid's radix-2 (2..32768), prime (3..509) and composite
// (6..255) sweeps.
const RADIX2: [usize; 6] = [16, 64, 256, 1024, 4096, 16384];
const PRIME: [usize; 3] = [17, 127, 509];
const COMPOSITE: [usize; 3] = [24, 100, 255];

fn bench_sizes(c: &mut Criterion, group_name: &str, sizes: &[usize]) {
    let mut group = c.benchmark_group(group_name);
    let mut rng = StdRng::seed_from_u64(0);
    for &n in sizes {
        let fft = Fft::<f32>::new(n, Direction::Forward);
        let x: Vec<Complex32> =
            (0..n).map(|_| Complex32::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect();
        let mut y = vec![Complex32::new(0.0, 0.0); n];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| {
                fft.run(black_box(&x), &mut y);
                black_box(&y);
            })
        });
    }
    group.finish();
}

fn fft_forward(c: &mut Criterion) {
    bench_sizes(c, "fft_radix2", &RADIX2);
    bench_sizes(c, "fft_prime", &PRIME);
    bench_sizes(c, "fft_composite", &COMPOSITE);
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = fft_forward
}
criterion_main!(benches);

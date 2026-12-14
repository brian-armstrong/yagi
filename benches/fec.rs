//! Forward error correction and CRC benchmarks, mirroring liquid-dsp's
//! `src/fec/bench/{fec_encode,fec_decode,fecsoft_decode,crc}_benchmark.c`.
//!
//! One iteration is one liquid "trial": a single encode or decode of a
//! `MSG_LEN`-byte message, or one CRC key over `CRC_LEN` bytes. Throughput is
//! in decoded message bytes.

use std::time::Duration;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rand::{rngs::StdRng, Rng, SeedableRng};
use yagi::fec::{generate_key, CrcScheme, Fec, FecScheme};

const MSG_LEN: usize = 64;
const CRC_LEN: usize = 256;

// A representative subset of liquid's scheme list. The convolutional and
// Reed-Solomon schemes are skipped by liquid unless it is built with libfec.
const SCHEMES: [FecScheme; 9] = [
    FecScheme::Rep3,
    FecScheme::Hamming74,
    FecScheme::Hamming84,
    FecScheme::Hamming128,
    FecScheme::Golay2412,
    FecScheme::Secded7264,
    FecScheme::ConvV27,
    FecScheme::ConvV29P23,
    FecScheme::RsM8,
];

// Schemes liquid also benchmarks with soft-decision decoding.
const SOFT_SCHEMES: [FecScheme; 4] = [FecScheme::Rep3, FecScheme::Hamming74, FecScheme::Hamming128, FecScheme::ConvV27];

fn message(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n).map(|_| rng.gen()).collect()
}

fn encode(c: &mut Criterion) {
    let msg = message(0, MSG_LEN);
    let mut group = c.benchmark_group("fec_encode_n64");
    group.throughput(Throughput::Bytes(MSG_LEN as u64));
    for scheme in SCHEMES {
        let mut q = Fec::new(scheme).unwrap();
        let mut enc = vec![0u8; q.enc_msg_len(MSG_LEN).unwrap()];
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| {
                q.encode(black_box(&msg), &mut enc).unwrap();
                black_box(&enc);
            })
        });
    }
    group.finish();
}

fn decode(c: &mut Criterion) {
    let msg = message(1, MSG_LEN);
    let mut group = c.benchmark_group("fec_decode_n64");
    group.throughput(Throughput::Bytes(MSG_LEN as u64));
    for scheme in SCHEMES {
        let mut q = Fec::new(scheme).unwrap();
        let mut enc = vec![0u8; q.enc_msg_len(MSG_LEN).unwrap()];
        q.encode(&msg, &mut enc).unwrap();
        let mut dec = vec![0u8; MSG_LEN];
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| {
                q.decode(MSG_LEN, black_box(&enc), &mut dec).unwrap();
                black_box(&dec);
            })
        });
    }
    group.finish();
}

fn decode_soft(c: &mut Criterion) {
    let msg = message(2, MSG_LEN);
    let mut group = c.benchmark_group("fecsoft_decode_n64");
    group.throughput(Throughput::Bytes(MSG_LEN as u64));
    for scheme in SOFT_SCHEMES {
        let mut q = Fec::new(scheme).unwrap();
        let mut enc = vec![0u8; q.enc_msg_len(MSG_LEN).unwrap()];
        q.encode(&msg, &mut enc).unwrap();
        // one byte per encoded bit, most significant bit first: 0 or 255
        let soft: Vec<u8> = enc
            .iter()
            .flat_map(|&byte| (0..8).rev().map(move |k| if (byte >> k) & 1 == 1 { 255 } else { 0 }))
            .collect();
        let mut dec = vec![0u8; MSG_LEN];
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| {
                q.decode_soft(MSG_LEN, black_box(&soft), &mut dec).unwrap();
                black_box(&dec);
            })
        });
    }
    group.finish();
}

fn crc(c: &mut Criterion) {
    let msg = message(3, CRC_LEN);
    let mut group = c.benchmark_group("crc_n256");
    group.throughput(Throughput::Bytes(CRC_LEN as u64));
    for scheme in [CrcScheme::Checksum, CrcScheme::Crc8, CrcScheme::Crc16, CrcScheme::Crc24, CrcScheme::Crc32] {
        group.bench_function(BenchmarkId::from_parameter(scheme.short_name()), |b| {
            b.iter(|| generate_key(scheme, black_box(&msg)))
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
    targets = encode, decode, decode_soft, crc
}
criterion_main!(benches);

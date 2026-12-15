// Reference data from the liquid-dsp 1.6.0 C library: sumproduct_phi(), and
// fec_sumproduct() for the decision and parity result, cross-checked against the
// same loop run with fec_sumproduct_step() for the step count and the posterior
// LLRs. Cases: the H matrix and LLRs of liquid's sandbox/fec_sumproduct_test.c;
// Hamming(7,4) with noiseless, weak, erased and infinite LLRs; degree-1 checks;
// and the (2m, m) codes of sumproduct_generate() from
// src/fec/bench/sumproduct_benchmark.c (m = 16, 32, 64), with a random message,
// BPSK, AWGN and LLR = 2y/sigma^2. Noise is drawn from the LCG
// s = 1664525 s + 1013904223 with the seed given in each case name, using
// u = ((s >> 8) + 0.5) / 2^24 and the Box-Muller transform. The generator program
// is not included in this repository. Floats are IEEE-754 bit patterns.

#[rustfmt::skip]
const PHI_VECTORS: &[(u32, u32)] = &[
    (0x00000000, 0x41dd0c55), // phi(0) = 27.6310215
    (0x80000000, 0x41dd0c55), // phi(-0) = 27.6310215
    (0x0da24260, 0x41dd0c55), // phi(1e-30) = 27.6310215
    (0x2b8cbccc, 0x41d9cdf0), // phi(1e-12) = 27.2255554
    (0x358637bd, 0x41682374), // phi(1e-06) = 14.5086555
    (0x3727c5ac, 0x41434c13), // phi(1e-05) = 12.2060728
    (0x37a7c5ac, 0x413834f1), // phi(2e-05) = 11.5129251
    (0x3812ccf7, 0x412f40c1), // phi(3.5e-05) = 10.9533091
    (0x38d1b717, 0x411e74af), // phi(0.0001) = 9.90348721
    (0x3a83126f, 0x40f33a98), // phi(0.001) = 7.60090256
    (0x3dcccccd, 0x403fc7b9), // phi(0.1) = 2.9965651
    (0x3f000000, 0x3fb412fa), // phi(0.5) = 1.40682912
    (0x3f800000, 0x3f459da7), // phi(1) = 0.771936834
    (0x40000000, 0x3e8b7056), // phi(2) = 0.27234143
    (0x40a00000, 0x3c5ccae6), // phi(5) = 0.0134761091
    (0x41100000, 0x39816416), // phi(9) = 0.000246793672
    (0x41700000, 0x35200003), // phi(15) = 5.96046618e-07
    (0x41800000, 0x34800001), // phi(16) = 2.38418608e-07
    (0x41880000, 0x33800000), // phi(17) = 5.96046448e-08
    (0x41900000, 0x33800000), // phi(18) = 5.96046448e-08
    (0x41a00000, 0x80000000), // phi(20) = -0
    (0x41dd0c55, 0x80000000), // phi(27.631) = -0
    (0x42c80000, 0x80000000), // phi(100) = -0
    (0x7149f2ca, 0x80000000), // phi(1e+30) = -0
    (0x7f800000, 0x80000000), // phi(inf) = -0
];

#[rustfmt::skip]
const H_SANDBOX: (usize, usize, &[u8]) = (4, 8, &[
    1, 1, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 1, 1, 0, 0,
    1, 0, 0, 1, 0, 0, 1, 0,
    0, 1, 0, 0, 1, 0, 0, 1,
]);

#[rustfmt::skip]
const H_HAMMING74: (usize, usize, &[u8]) = (3, 7, &[
    1, 0, 1, 0, 1, 0, 1,
    0, 1, 1, 0, 0, 1, 1,
    0, 0, 0, 1, 1, 1, 1,
]);

#[rustfmt::skip]
const H_DEG1: (usize, usize, &[u8]) = (1, 1, &[
    1,
]);

#[rustfmt::skip]
const H_DEG1B: (usize, usize, &[u8]) = (2, 2, &[
    1, 1,
    0, 1,
]);

// bench matrices are generated in the Rust test by the port of sumproduct_generate()
#[rustfmt::skip]
const SUMPRODUCT_VECTORS: &[SumProductVector] = &[
    SumProductVector {
        name: "sandbox",
        h: MatrixSource::Dense(H_SANDBOX),
        max_steps: 10,
        llr: &[
            0x3f4cccce, 0x3f4cccce, 0xc0666667, 0x4019999b, 0x40000001, 0xc08cccce, 0xbfccccce, 0xc099999b,
        ],
        parity_pass: true,
        steps: 7,
        c_hat: &[1, 0, 1, 0, 1, 1, 1, 1],
        posterior: &[
            0xbf85d1b9, 0x3f2bf840, 0xc05cc524, 0x3ebd470c, 0xbfa73954, 0xc04617ba, 0xbf9e9890, 0xc09b9e68,
        ],
    },
    SumProductVector {
        name: "sandbox_max1",
        h: MatrixSource::Dense(H_SANDBOX),
        max_steps: 1,
        llr: &[
            0x3f4cccce, 0x3f4cccce, 0xc0666667, 0x4019999b, 0x40000001, 0xc08cccce, 0xbfccccce, 0xc099999b,
        ],
        parity_pass: false,
        steps: 1,
        c_hat: &[1, 1, 1, 1, 1, 1, 1, 1],
        posterior: &[
            0xbf99a0ca, 0xbff29790, 0xc053cab2, 0xbcfa57c0, 0xbf87a51d, 0xc039a6ec, 0xbf71a68b, 0xc0868938,
        ],
    },
    SumProductVector {
        name: "hamming74_noiseless",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 10,
        llr: &[
            0xc0800000, 0x40800000, 0xc0800000, 0x40800000, 0xc0800000, 0x40800000, 0xc0800000,
        ],
        parity_pass: true,
        steps: 1,
        c_hat: &[1, 0, 1, 0, 1, 0, 1],
        posterior: &[
            0xc0dcdf7e, 0x40dcdf7e, 0xc11cdf7e, 0x40dcdf7e, 0xc11cdf7e, 0x411cdf7e, 0xc14b4f3d,
        ],
    },
    SumProductVector {
        name: "hamming74_weak_flip",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 10,
        llr: &[
            0xc0800000, 0x40800000, 0xc0800000, 0x40800000, 0x3f000000, 0x40800000, 0xc0800000,
        ],
        parity_pass: true,
        steps: 1,
        c_hat: &[1, 0, 1, 0, 1, 0, 1],
        posterior: &[
            0xc062588d, 0x40dcdf7e, 0xc0ce0bc4, 0x4062588d, 0xc0a9befc, 0x40ce0bc5, 0xc0bf380b,
        ],
    },
    SumProductVector {
        name: "hamming74_soft",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 10,
        llr: &[
            0xbfc00000, 0x3f4ccccd, 0xc0000000, 0xbe99999a, 0xbf8ccccd, 0x3fd9999a, 0xbf666666,
        ],
        parity_pass: true,
        steps: 2,
        c_hat: &[1, 0, 1, 0, 1, 0, 1],
        posterior: &[
            0xbff47c20, 0x3fb8e95e, 0xc0276399, 0x3ed4da1e, 0xbfc080c2, 0x3ff58aa6, 0xbfd55076,
        ],
    },
    SumProductVector {
        name: "hamming74_two_errors",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 20,
        llr: &[
            0x40800000, 0x00000000, 0xc0800000, 0xc0800000, 0xc0800000, 0x40800000, 0xc0800000,
        ],
        parity_pass: false,
        steps: 20,
        c_hat: &[0, 0, 1, 1, 1, 0, 1],
        posterior: &[
            0x4027f5ca, 0x3e3e854d, 0xc027f5ca, 0xc027f5ca, 0xbe8d3624, 0x4027f5ca, 0xbe8d3624,
        ],
    },
    SumProductVector {
        name: "hamming74_extreme",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 5,
        llr: &[
            0x7f800000, 0xff800000, 0x00000000, 0x80000000, 0x7149f2ca, 0xf149f2ca, 0x0da24260,
        ],
        parity_pass: false,
        steps: 5,
        c_hat: &[0, 1, 0, 0, 0, 1, 0],
        posterior: &[
            0x7f800000, 0xff800000, 0x00000000, 0x00000000, 0x7149f2ca, 0xf149f2ca, 0x0da24260,
        ],
    },
    SumProductVector {
        name: "hamming74_all_zero",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 5,
        llr: &[
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ],
        parity_pass: true,
        steps: 1,
        c_hat: &[0, 0, 0, 0, 0, 0, 0],
        posterior: &[
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ],
    },
    SumProductVector {
        name: "hamming74_inf_wrong",
        h: MatrixSource::Dense(H_HAMMING74),
        max_steps: 4,
        llr: &[
            0xff800000, 0x7f800000, 0xff800000, 0x7f800000, 0xff800000, 0x7f800000, 0x7f800000,
        ],
        parity_pass: false,
        steps: 4,
        c_hat: &[1, 0, 1, 0, 1, 0, 0],
        posterior: &[
            0xff800000, 0x7f800000, 0xff800000, 0x7f800000, 0xff800000, 0x7f800000, 0x7f800000,
        ],
    },
    SumProductVector {
        name: "deg1_fail",
        h: MatrixSource::Dense(H_DEG1),
        max_steps: 7,
        llr: &[
            0xc2c80000,
        ],
        parity_pass: false,
        steps: 7,
        c_hat: &[1],
        posterior: &[
            0xc290bceb,
        ],
    },
    SumProductVector {
        name: "deg1b_fail",
        h: MatrixSource::Dense(H_DEG1B),
        max_steps: 3,
        llr: &[
            0x40a00000, 0xc2480000,
        ],
        parity_pass: false,
        steps: 3,
        c_hat: &[1, 1],
        posterior: &[
            0xc1b50c55, 0xc18af3ab,
        ],
    },
    SumProductVector {
        name: "deg1b_pass",
        h: MatrixSource::Dense(H_DEG1B),
        max_steps: 3,
        llr: &[
            0x40a00000, 0xc1a00000,
        ],
        parity_pass: true,
        steps: 2,
        c_hat: &[0, 0],
        posterior: &[
            0x414a188c, 0x414a18a9,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma0.5_seed1_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0x40df75ca, 0x409251f3, 0xc01d090a, 0xc13dcff4, 0x40bb59f8, 0x409f7274, 0xc0fecf8d, 0xc0ea98a9,
            0x415e3c9c, 0xc154046b, 0x414f06a0, 0x40f01ed0, 0xc0dad810, 0xc155e227, 0x411cb624, 0xc0b9ddcc,
            0xc0a533a2, 0xc005e564, 0x41026f2e, 0xc0b346ce, 0x4154c588, 0xc0813c63, 0x40ba5da2, 0xc16004bc,
            0x4127ae97, 0x40715af4, 0x41018000, 0x40836426, 0xc090854c, 0x409b86e0, 0xc098e986, 0x40fee4f1,
        ],
        parity_pass: true,
        steps: 1,
        c_hat: &[0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        posterior: &[
            0x418c8df7, 0x41c974a5, 0xc19a8dc4, 0xc1e2b2df, 0x410f3d26, 0x41baaab0, 0xc1b36f6e, 0xc1bf245c,
            0x41955ade, 0xc1d2fc7b, 0x41cb8360, 0x41c96c8f, 0xc113c0fa, 0xc1d58e23, 0x41b4d872, 0xc1b88a94,
            0xc1139e24, 0xc0ed5ecb, 0x415ca3d4, 0xc100e2e9, 0x418ef698, 0xc1240e00, 0x4134b6ce, 0xc1ae79dc,
            0x417765d4, 0xbfe204d8, 0x416cefa4, 0x40d1c794, 0xc10946ee, 0x4126f346, 0xc12633b4, 0x4126a1ad,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma0.8_seed2_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0xbf5e2711, 0x402cd774, 0x4024ed2f, 0xc093e5be, 0xbf25f8d4, 0x40bd75a3, 0xbf3edb72, 0x3fda7068,
            0xc0cd5661, 0xc09a9778, 0xbfcd24d0, 0x4087f810, 0xbfda459f, 0xbfa36bf7, 0x40a5a862, 0x40857a0e,
            0xc03c5b23, 0x40a603fd, 0x40bb875d, 0xc0aba98e, 0x3eb29875, 0x40606059, 0x40c5f74b, 0xc027ead7,
            0xbf9a0ffa, 0xc04fdd23, 0xc09cf746, 0x3f89e893, 0xc0f8f614, 0x404f77b7, 0xbfeedaa7, 0x400a15be,
        ],
        parity_pass: true,
        steps: 2,
        c_hat: &[0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0],
        posterior: &[
            0x4049fb7e, 0x40f1919f, 0x403fe1c7, 0xc0303bd8, 0xc03f1c58, 0x4109eff0, 0x40329788, 0x40b501b0,
            0xc0df3b8b, 0xc0fb9ca4, 0xc04ad663, 0x402be495, 0xbff1f9f0, 0xc05638a6, 0x40cc47ce, 0x401ebac3,
            0xc0562af6, 0x40b3c931, 0xbe6cf940, 0xc0ca1396, 0x4022e3ac, 0x40685c43, 0x40edc595, 0xc03b260f,
            0x401d0c27, 0xc042353a, 0xc0d00ea2, 0xbf2d19c8, 0xc1333523, 0x407bdb27, 0xc067b1a9, 0x40081210,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma1.0_seed3_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0xbeb8cd80, 0xc0453acc, 0xbfdfc7b3, 0xc092f644, 0xbec7e3d0, 0xbf4c5b56, 0xbf809e9b, 0xc00e6786,
            0x4045d070, 0xc09c7c13, 0xbec96378, 0xbe5e7618, 0xbff70859, 0xc0a68867, 0xbfc035ca, 0xc06edbb5,
            0xc0a68f41, 0xc0075739, 0xbf2b38d8, 0x4061f1da, 0xbf21df3c, 0xc0219a85, 0xc00d1e2a, 0x40ae8f54,
            0xbfffa709, 0xc08f12c8, 0x4056385e, 0x3f56b9b0, 0xc032e431, 0xbebee7c8, 0x40739c3e, 0xc02b6a5a,
        ],
        parity_pass: false,
        steps: 10,
        c_hat: &[0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        posterior: &[
            0x3fa27ffb, 0xc13219fa, 0xc1065cf5, 0xc01dcf15, 0x3fbedbbc, 0xc127b780, 0xc100c80c, 0x3ec931e8,
            0x402fec54, 0xc124d4f2, 0x40fc4cb7, 0xbe2361ea, 0xc000970b, 0xc145c06d, 0xc126bc04, 0xbf9fc02a,
            0xc125f5b9, 0xc016ebb1, 0xbf132f4f, 0x40f38ac8, 0xc11dacfa, 0xc0210629, 0xc00598e1, 0x410ce07d,
            0xc11a12d0, 0xc08a2790, 0x40564195, 0x40df707a, 0xc117e893, 0x3ef2d762, 0x3fce4d84, 0xc0f0663d,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma1.0_seed4_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0xbdcc4f60, 0xbfa03463, 0xbf94521d, 0xc0cc243d, 0x408bb243, 0xc04b2e52, 0x3f21936a, 0x3f6e6b56,
            0xbf61957c, 0xc035feb1, 0xc0e0076f, 0x404f0fcc, 0xc08c668a, 0xbf55e408, 0xbf3ed514, 0x3f16d9be,
            0x3e4d35c0, 0xc02de018, 0xc0b972f0, 0xc00d439f, 0xc00c6201, 0x409fb512, 0x4053c4b1, 0x40af2390,
            0xbf486494, 0x3fa4f88e, 0xbf46c326, 0x40878642, 0xbee96094, 0xbf8fe6c6, 0xc013be8e, 0x400601d5,
        ],
        parity_pass: true,
        steps: 1,
        c_hat: &[0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0],
        posterior: &[
            0x4063ae71, 0xc00829f6, 0xc021b450, 0xc0ed83db, 0x40973e8f, 0xc0677789, 0x4031b450, 0x4027aaae,
            0xbff8d91a, 0xc06ccebc, 0xc0fa9633, 0x408bfaf2, 0xc0974fb2, 0xc00cb6a1, 0xc020ac7b, 0x40a79d0e,
            0xbe55a036, 0xc027cde4, 0xc0cabde2, 0xc0255226, 0xc025b0bc, 0x409e6b29, 0x40628fe9, 0x40b61f20,
            0xbfba0eb2, 0x4007c653, 0xbfcff63e, 0x4091cdc3, 0xbfb7d9c9, 0xbf8abfdf, 0xc023b51b, 0x400d4ad7,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma1.2_seed5_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0xbe2627f0, 0xbf230379, 0x3f978243, 0xc01860a3, 0xc0436ce5, 0x3f8965dd, 0x3fe0726c, 0x400b1fc8,
            0xbf964829, 0xbfaeb02d, 0x3f9d3bf8, 0x3f4934de, 0x3f17ee66, 0xc04f8e91, 0x405310cf, 0x3f779fdc,
            0x3f8e6087, 0xc09b0b8d, 0xbf2115a6, 0xbfaffef6, 0xc0156957, 0x3f77718c, 0xc0335af9, 0x3fe02432,
            0xbff7b138, 0xbf3c56d8, 0xc0a0b7ad, 0xbfd7df1b, 0xbf9d1846, 0xbfaf5b37, 0xbf867b71, 0x3ffb60b2,
        ],
        parity_pass: false,
        steps: 10,
        c_hat: &[1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        posterior: &[
            0xbea633a6, 0xbf51c9a0, 0x3f458826, 0xc015a532, 0xc03696eb, 0x3e79a33a, 0x3faef0fc, 0x3faa74ff,
            0xbf7fa2f0, 0xbf4d9806, 0x3f398ceb, 0x3f779c25, 0xbe536a9e, 0xc02fbea6, 0x40374114, 0x3f1061a8,
            0x3f88fdef, 0xc097a290, 0xbf30a9fb, 0xbf22183c, 0xc01b88ca, 0x3f70d388, 0xc00d1c50, 0x3fe33044,
            0xbf9cabf3, 0xbf327e41, 0xc09e79f5, 0xbf9efa56, 0xbf9348d1, 0xbfa1feef, 0xbf8a44b9, 0x3ffce5c0,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma1.2_seed6_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0x3d8c0b85, 0x3fd2cd04, 0xbdbaa760, 0xc0169cea, 0x40242bb0, 0x3fe2d07c, 0xbd784cc1, 0x400f0499,
            0x3feb5bae, 0xbe24fffe, 0xbec4d72a, 0xc0669c24, 0xbd5c4f4e, 0xbf8c9028, 0x4009071c, 0x40397af1,
            0xbf72fa12, 0x3e9a0635, 0x405326e1, 0x4017cd78, 0x3f1eafb5, 0xbff6f2f4, 0xbe0d635b, 0xbf8d447d,
            0x3fdea48d, 0xbf3346d3, 0x3ff0b1bd, 0xbec7b75a, 0x3f54126b, 0xc0430883, 0xc021a1ba, 0x3fe9cb10,
        ],
        parity_pass: false,
        steps: 10,
        c_hat: &[1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0],
        posterior: &[
            0xbf4e1a9f, 0x3fd9a863, 0xbe6c64b8, 0xc119d7f0, 0x4013de5a, 0x3fddefb2, 0xbd8aa24b, 0x40d78ef6,
            0x3fab2c5d, 0xbf188dba, 0xbea49828, 0xc10b7fd9, 0xbd01e488, 0xbfbd22cb, 0x40073d75, 0x4108e4fb,
            0xbfac1761, 0x3e8f1b0f, 0x40fd7320, 0x401818d4, 0x3f42ef77, 0xbfe41d36, 0xc0cf2c81, 0xbf8897f9,
            0x3fdb58ea, 0xbf0a36fe, 0x40d265a6, 0xbec847b2, 0x3e7b6708, 0xc037f349, 0xc0d311d1, 0x3fe875ee,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma1.5_seed7_max10",
        h: MatrixSource::Bench(16),
        max_steps: 10,
        llr: &[
            0x3d9022f2, 0x3db0abc7, 0xc031a3ea, 0xbf679929, 0x3ec4de6e, 0x3fc8cc00, 0xbfde3734, 0x400c18cd,
            0xbf8f070e, 0xbd823332, 0x3e9cb8eb, 0xc02df2f9, 0x3e18f1a4, 0xbfa0d342, 0x3e65bf64, 0xbfb02552,
            0x3f7797c0, 0x3fcb68f5, 0x3f867e92, 0xc010bdc6, 0xc04ab7f2, 0x4057464e, 0x3f760897, 0xbfd19e05,
            0xbe0072eb, 0xbf2c99b7, 0x3fbe713b, 0xbf29a157, 0x3b7af1c7, 0x4018d77d, 0x3ef867c4, 0x3f4b8aec,
        ],
        parity_pass: false,
        steps: 10,
        c_hat: &[1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        posterior: &[
            0xbe1c5704, 0xbe8118b5, 0xc02cfb86, 0xbfaf948b, 0x3ec78537, 0x3fc58c49, 0xbfd9e446, 0x40350838,
            0xbf909d00, 0xbe0fde36, 0x3f444a5c, 0xc026e97a, 0x3e5cbc48, 0xbf9d4351, 0x3f78948e, 0xbfc04db6,
            0x3f707eef, 0x3fcad9d3, 0xbe967e34, 0xc014fdfc, 0xc04acc9c, 0x40577851, 0x3fc5383c, 0xbfdee257,
            0xbd736a42, 0xbf303fa8, 0x3fe224c4, 0x3dfa7078, 0x3c78ebbe, 0x4018c029, 0x3f80b418, 0x3f8c273e,
        ],
    },
    SumProductVector {
        name: "bench_m16_sigma1.5_seed7_max1",
        h: MatrixSource::Bench(16),
        max_steps: 1,
        llr: &[
            0x3d9022f2, 0x3db0abc7, 0xc031a3ea, 0xbf679929, 0x3ec4de6e, 0x3fc8cc00, 0xbfde3734, 0x400c18cd,
            0xbf8f070e, 0xbd823332, 0x3e9cb8eb, 0xc02df2f9, 0x3e18f1a4, 0xbfa0d342, 0x3e65bf64, 0xbfb02552,
            0x3f7797c0, 0x3fcb68f5, 0x3f867e92, 0xc010bdc6, 0xc04ab7f2, 0x4057464e, 0x3f760897, 0xbfd19e05,
            0xbe0072eb, 0xbf2c99b7, 0x3fbe713b, 0xbf29a157, 0x3b7af1c7, 0x4018d77d, 0x3ef867c4, 0x3f4b8aec,
        ],
        parity_pass: false,
        steps: 1,
        c_hat: &[1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0],
        posterior: &[
            0xbe116a6a, 0xbe8dd652, 0xc032d54c, 0xbfc881d8, 0x3ec40681, 0x3fc5c0b6, 0xbfdfb5b8, 0x4050d929,
            0xbf8e27f5, 0x3cd818af, 0x3e2fa3d8, 0xc055b960, 0x3e3ffee2, 0xbf9cebf7, 0x3f87fd08, 0xbfe94587,
            0x3f6f8a45, 0x3fcb8998, 0x3f199f14, 0xc012a884, 0xc04a9ef4, 0x40571abe, 0x3fecd924, 0xbfd4a8c2,
            0xbdd168fa, 0xbf304688, 0x400659a3, 0xbef2d6ac, 0x3b054fc4, 0x40186880, 0x3f650b4e, 0x3f6ef57d,
        ],
    },
    SumProductVector {
        name: "bench_m32_sigma0.9_seed8_max10",
        h: MatrixSource::Bench(32),
        max_steps: 10,
        llr: &[
            0x404a62d7, 0x40d4b215, 0x401c311f, 0xc0340897, 0xbf82078a, 0xc0435c90, 0xbff9929c, 0xc09c590b,
            0xc0681ea7, 0x408c0eae, 0x3fba7d44, 0x40a05e8c, 0x40dc00e1, 0x3f5b984e, 0xc075a10d, 0x3f89a1f9,
            0xc0ef1a28, 0xbf2d0cee, 0xc0adbb45, 0x3fd40b2a, 0xbf34d4ca, 0x3e95c73b, 0xbf917b8f, 0xc0465f99,
            0xc00688fc, 0xc0a8fe67, 0x3d10a8b8, 0xc0c203a0, 0x4066175a, 0x401e2d35, 0x404e554d, 0x3e2acb1d,
            0xbf82ed05, 0x3fa9631c, 0x40960201, 0xbfaad37f, 0xc074fad2, 0xbe8fd1d4, 0xbf885954, 0xc0bec751,
            0x3f9df4c8, 0xc0356c15, 0x410f5344, 0xc0be4757, 0x3d1ce5be, 0x4093e424, 0x3e83a980, 0xc00de39c,
            0xbfa90dd7, 0x40c9a140, 0x3f9cd983, 0xc0118fe1, 0xc092b159, 0xbfd6778e, 0x3ed8af61, 0xc0a885b8,
            0xc049a552, 0x4050d2e4, 0xc02e1e89, 0x3eb22476, 0xc09cc925, 0xc0a22b3d, 0xbf6530e2, 0x4062b517,
        ],
        parity_pass: false,
        steps: 10,
        c_hat: &[0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0],
        posterior: &[
            0x3f1258ef, 0x4101db4c, 0x41591db6, 0xc0bf4bcd, 0x3c43f7a0, 0xc04a7da7, 0xc1832dbb, 0xc0e9fc7d,
            0xc00e2027, 0x40c04a86, 0x412ad5cc, 0x4103b91e, 0x404b27fb, 0x4025f4f7, 0xc18416ce, 0x40038774,
            0xc05b0947, 0x4029f2a3, 0xc1803005, 0xc0a7d8aa, 0xbf0c6cc0, 0x3ff5837f, 0xc19d2ff8, 0xc0bc6fbe,
            0xbfca7470, 0xc102abe2, 0xc1747642, 0xc115bcbf, 0x3f3689b0, 0x40af836c, 0x4181ddbc, 0x409aa628,
            0xc01ac88a, 0x3fac538c, 0x40a8dee3, 0xc129c4dd, 0xc0bffd38, 0xbea1efc1, 0xc09028a4, 0xc16c451e,
            0x3fffad33, 0xc035c90f, 0x4123f0f3, 0xc1566832, 0xbfc648b1, 0x404f3e54, 0x3ffa841b, 0xc1720799,
            0x3f8ab1b7, 0x40732abd, 0x40042bfa, 0xc12a8e57, 0xc0a2b6f0, 0xbfcfc7f2, 0x4002329b, 0xc12ad3e6,
            0xc04f7829, 0x4000d642, 0xc0a6a6fe, 0x4129d80f, 0xc071858c, 0xc09f2c6a, 0x3ff9e5ad, 0x415672b3,
        ],
    },
    SumProductVector {
        name: "bench_m64_sigma0.8_seed9_max10",
        h: MatrixSource::Bench(64),
        max_steps: 10,
        llr: &[
            0x408651cc, 0x4084e9b9, 0xbf6b4d27, 0x3fdc16f4, 0x401b030d, 0x409092a4, 0x41016d7e, 0xc0652a30,
            0x406744a2, 0x40b01f7f, 0xbf4f24f0, 0xc0123aaf, 0x40082061, 0x4014f97e, 0x40a43794, 0xc0923695,
            0x3f937460, 0x400f5ada, 0x3ff21585, 0xc0140d03, 0xbf1414c9, 0xc0232cdf, 0x40d8eab4, 0xc0388961,
            0x3ee9ab9a, 0x4050615d, 0x40aabdea, 0xc02ed1f2, 0xc0e8a772, 0x3b2c2aff, 0x3f63dc52, 0x40107277,
            0x40943227, 0xc083855c, 0xbfae8eee, 0xc09393d0, 0x40e2fcbb, 0xbfee5aa3, 0x3fe96d5b, 0xbfbd594b,
            0xbf92c80e, 0x4151b4f8, 0xc0e26b29, 0x3f9a61ba, 0xc009e691, 0x40998668, 0xc04ccaf0, 0x4092a5f2,
            0xc0b923ab, 0xc0a1ee66, 0xc05f2b19, 0x3f893eb4, 0x4065e032, 0x40dc7069, 0x408f5254, 0x3f038b35,
            0x3f84ab9f, 0xbfb403bd, 0xbbe28fff, 0x408a6671, 0xc0a160c2, 0xc0eae63d, 0x40d732fd, 0xc0b6bb50,
            0x40804ae6, 0x405ac558, 0xc04147f4, 0xc0d28c04, 0x4099d6b6, 0xc0b605af, 0xbb221f1f, 0xc0a1cd29,
            0xbfde451e, 0xbe80ed6b, 0x409a8ffe, 0xbfbbd4ff, 0x400db11a, 0xbc6f3c87, 0x3fad0a56, 0x408c8d63,
            0x40693360, 0xc0770496, 0xc0ae3773, 0x3f2df68b, 0xbeaac9df, 0xc0d05183, 0xc068c8fd, 0x409f5dbf,
            0xbd585445, 0x404d2b03, 0x40408b33, 0x3fcfa36e, 0xc00844a1, 0x4046192a, 0xc07ece1b, 0xc01d484e,
            0x40316ba3, 0xbfac2fd6, 0xc0a4fd95, 0x40d4a483, 0xc0b4edac, 0x404c7aa4, 0xc0cc2939, 0xc08dfb51,
            0x3f306ad7, 0x4059143d, 0xc04fa128, 0x4014f29d, 0xc0f30780, 0x40d2503e, 0xbfc162ae, 0x3fa206a1,
            0x3e9e3d34, 0xc06e7b52, 0xc01499bd, 0x4020dfd4, 0x40ad43ac, 0xc04b07fb, 0xc08057ed, 0xbd282261,
            0x3fd50106, 0xc11dd07f, 0x40b60394, 0xc0b23c64, 0xc01acc91, 0x40aefc3e, 0xc03e8221, 0x3d93c6c2,
        ],
        parity_pass: true,
        steps: 4,
        c_hat: &[0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0],
        posterior: &[
            0x41aefc02, 0x419d6a9d, 0xc1788666, 0x419662f9, 0x41c0d816, 0x4165e2c0, 0x41bb2d26, 0xc192d146,
            0x4208eb99, 0x419ba7c4, 0xc163d6b8, 0xc1abd1d0, 0x41d110d0, 0x418a7ef9, 0x4156343c, 0xc15a20e2,
            0x41a0d829, 0x41902c4a, 0x416afc0e, 0xc18bdf0d, 0xc1bee7e4, 0xc1523f13, 0x419ec9b8, 0xc16df401,
            0x41b3b877, 0x41bb6bfc, 0x41d47880, 0xc19bc952, 0xc1b2c4c9, 0xc13eec48, 0xc15da453, 0x419631c4,
            0x41c27241, 0xc1af8ab2, 0xc198c2ab, 0xc1c3dc3d, 0x41dfae96, 0xc0f92a08, 0x41753737, 0xc19242dd,
            0xc1a240be, 0x41cc75b1, 0xc1aced00, 0xc182f8c2, 0xc1a60b76, 0x413238c8, 0xc17911ed, 0x417bf1f0,
            0xc1ce52e0, 0xc190b81c, 0xc14981de, 0xc133cd08, 0x415cfd40, 0x415d35b2, 0x41c59362, 0x4155f926,
            0x418186ad, 0xc170f396, 0xc18f5072, 0x419b9c6e, 0xc198bbf7, 0xc1c1400a, 0x41c3ebba, 0xc161b53a,
            0x413d6a3f, 0x41966892, 0xc117a186, 0xc151a7c5, 0x41702907, 0xc180acd9, 0xc0aaf4da, 0xc15b8282,
            0xc1473a75, 0x415acf8b, 0x40fb6006, 0xc1225413, 0x4158625c, 0xc15b4a85, 0xc0a7ec30, 0x413e393a,
            0x41311b28, 0xc15c9f4a, 0xc1237714, 0xc13000a6, 0x4131d542, 0xc18112da, 0xc0e153c0, 0x4163b274,
            0xc0f7de0d, 0x415ca070, 0x41030df0, 0x412475ce, 0xc0f91676, 0x4193d30c, 0xc119175f, 0xc141f11c,
            0x40f7db98, 0xc18fd886, 0xc12f042a, 0x415a9088, 0xc13ea4df, 0x418047bc, 0xc11ed5cd, 0xc145fa64,
            0xc0f85a01, 0x415cc818, 0xc10c2d2d, 0x4137ef93, 0xc1524907, 0x419f0146, 0xc1061a43, 0x4131faaa,
            0x412aafdc, 0xc19541a8, 0xc1056855, 0x4132b3e8, 0x41863221, 0xc1926e35, 0xc11044f9, 0xc1327328,
            0x40f8e8b6, 0xc1b8ea96, 0x4141a15e, 0xc13f0776, 0xc164f303, 0x419d4ab3, 0xc10703ee, 0x41230126,
        ],
    },
    SumProductVector {
        name: "bench_m64_sigma1.1_seed10_max10",
        h: MatrixSource::Bench(64),
        max_steps: 10,
        llr: &[
            0x40255345, 0x4052f679, 0xbfaf0821, 0x406b73d3, 0x402aef9b, 0xbfcbf7d4, 0xbf2501fe, 0xbfc28426,
            0xc00b5c8f, 0x3fa38488, 0x401551f4, 0xbede8ba7, 0xbe8e40d6, 0xbf06599f, 0xbfd9fc4c, 0xbf6e9e2e,
            0x402fd56d, 0x3fc1448b, 0x40910a8d, 0xc047acb3, 0x3bfe99af, 0xbf9b666e, 0x3f9e2693, 0x3f2a3305,
            0x3f99efed, 0xbf1df9f6, 0x3f2eaaf7, 0x40b4d380, 0xc02198f8, 0x408e019c, 0x3f7774a8, 0xbef9d836,
            0x40313a25, 0x3cc118a5, 0xbf92d4db, 0xbd492e45, 0x3f2fc443, 0x3f2f77b1, 0xc0912ef8, 0x40000060,
            0xbfd1c763, 0xbf7b6181, 0x408168d0, 0x3fc36cca, 0x3ddd4bc1, 0x3fff1800, 0x403d4f37, 0xbed84205,
            0x404fadae, 0x4080872a, 0x4032c7dc, 0x402c197d, 0x3ebe0dfa, 0x40940baa, 0xbfcdd4f2, 0xc06a5441,
            0x40970ca2, 0x3f18780d, 0x40adf862, 0xbf43d900, 0xc041dd55, 0x40292436, 0x3f895633, 0x40384935,
            0x3efb30e1, 0x3f85dc98, 0xbf446c31, 0x401bdc1d, 0xc0c9ba17, 0x406c5f96, 0x408d2a4d, 0x3fc1770d,
            0x4036cfc0, 0xbf9267eb, 0x3ee79741, 0x3f927bde, 0x4084eb43, 0x40571164, 0x3f5435da, 0x3e015cbc,
            0x3f291f8e, 0xc0995d7f, 0x3f4beb35, 0x40a5d6bf, 0xbd15eebf, 0x4060b950, 0x3e73bae2, 0xbfe75859,
            0xbf27735e, 0xc0a1ca07, 0x40ab9b02, 0xbf7b5b5a, 0x3f3c8a80, 0x3fb99288, 0x3e9f1285, 0xbf77cf3a,
            0x3eb6bf7c, 0x3fcdd74e, 0xc0143005, 0x3f44de75, 0x406a9f3c, 0x3f00de20, 0xbfdba12c, 0xbf713268,
            0xbecdb9bd, 0xbfb24f7d, 0xc0269398, 0x3f11db48, 0xc006f0be, 0x406aa621, 0x4051571c, 0x3ffade44,
            0x404a89c4, 0xc04a9773, 0x407e5eda, 0x3f7c2ca3, 0x402473bb, 0x3f877581, 0xbf9de754, 0x403d6f42,
            0xbfd23750, 0xbfe41fc7, 0x40024a1d, 0xbffd6a40, 0x3fba2d2e, 0xc088367e, 0xbeeb0f63, 0xbfa9d931,
        ],
        parity_pass: false,
        steps: 10,
        c_hat: &[0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1],
        posterior: &[
            0x41568dbc, 0x4089eb6c, 0xc0588b51, 0x406775c8, 0x41658772, 0xc023b53f, 0xc00ac1a4, 0xbfab4602,
            0xc181ff21, 0x3fbdef04, 0x4098c372, 0x3e8388c3, 0x413848e5, 0xbf96f1fd, 0xbf337a28, 0xbf37102c,
            0x4190c274, 0x402e5711, 0x40b807f4, 0xc042232e, 0x41316c1a, 0xc01275f8, 0x3e7485e0, 0x3f1381b6,
            0x41377fd7, 0xbf91f91b, 0xbed9b486, 0x40b0f56b, 0xc1237c85, 0x408f8914, 0x3f2a78dc, 0xbe24665a,
            0x4134cf44, 0xbf343ce3, 0xc020b1ce, 0x3f4748d9, 0x410796a1, 0x3f277fa8, 0xc09657ab, 0x3fec9f71,
            0xc10f97b5, 0xbe14eeb0, 0x40d9c63b, 0x3fbaeba5, 0x41831fc3, 0x3fdf4758, 0x40a3fa81, 0xbe272356,
            0x41865987, 0x408ed22a, 0x40baa3c3, 0x4026ec4c, 0x4167037c, 0x40adcf24, 0xc0458dbc, 0xc054d7f3,
            0x41863952, 0x4027cfe7, 0x40f91b0d, 0xbdaf7e3a, 0xc17255c6, 0x4048afca, 0x3f29a189, 0x402e94c9,
            0x3f8935e7, 0x411ed788, 0xbf44ae85, 0x4018736d, 0xc0ccf371, 0x4134e7da, 0x4089fa05, 0x3fbe54eb,
            0x405b94d0, 0xc12ffd63, 0x3e2cc726, 0x402ee69a, 0x409b914b, 0x4150ca81, 0x3f393563, 0x3e985836,
            0xbed806a4, 0xc13735d0, 0x3f4c08a5, 0x40dbe301, 0xbdb2b7b5, 0x410f9140, 0x3e3acc89, 0xc01ecfd2,
            0xbf190970, 0xc10d1843, 0x40abc770, 0xc01460d6, 0x3f3e8627, 0xc0feb438, 0x3ea08c18, 0xbf18e34e,
            0x3e40c776, 0x41043bae, 0xc0140696, 0x3f554b20, 0x4061c3a6, 0x410970f1, 0xbfc80180, 0xbf735368,
            0xbd230f20, 0xc1036844, 0xc028a0bf, 0x3f167b75, 0xc00a9af4, 0x41235c63, 0x405166ff, 0x3ff47ece,
            0x405460c8, 0xc11b5c23, 0x407bbf84, 0x3f846ccb, 0x401e9228, 0x410d3211, 0xbf9c3134, 0x4009c907,
            0xbfdbf119, 0xc105be2f, 0x4001d299, 0xc029b24b, 0x3fc23f0b, 0xc1327d14, 0xbef2550c, 0xbfae8807,
        ],
    },
];

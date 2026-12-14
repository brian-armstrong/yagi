//
// sumproduct
//
// floating-point implementation of the sum-product algorithm
//

use crate::error::{Error, Result};
use crate::matrix::SparseMatrix;

/// Outcome of one [`SumProductDecoder::decode`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct SumProductStatus {
    /// Whether the hard decision of the last iteration satisfies every parity
    /// check. When this is `false` the decoder ran `max_steps` steps without
    /// converging and the hard decision is not a codeword.
    pub parity_pass: bool,
    /// Number of steps (iterations of the algorithm) run, from 1 to
    /// `max_steps`.
    pub steps: usize,
}

/// Soft-decision decoder for binary linear block codes, such as LDPC codes,
/// that runs the log-domain sum-product (belief propagation) algorithm on a
/// parity-check matrix.
///
/// The parity-check matrix `H` has `m` rows (checks) and `n` columns (code
/// bits). A word `c` of `n` bits is a codeword when `H c = 0` modulo two.
/// Each stored entry of `H` whose value is one is an edge between a check and
/// a bit; stored entries that hold zero are ignored.
///
/// Input is one log-likelihood ratio (LLR) per code bit,
/// `L = ln(P(bit = 0) / P(bit = 1))`, so a positive value favors a zero bit.
/// For BPSK that maps bit 0 to +1 and bit 1 to -1 over an AWGN channel with
/// noise variance `sigma^2`, `L = 2 y / sigma^2`.
///
/// # Algorithm
///
/// With `phi(x) = -ln(tanh(x / 2))`, each iteration computes, for every edge
/// between check `j` and bit `i`,
///
/// ```text
/// Lr[j,i] = prod_{i' != i} sign(Lq[j,i']) * phi( sum_{i' != i} phi(|Lq[j,i']|) )
/// Lq[j,i] = L[i] + sum_{j' != j} Lr[j',i]
/// LQ[i]   = L[i] + sum_{j} Lr[j,i]
/// ```
///
/// where the products and sums over `i'` run over the other bits of check `j`
/// and the sums over `j'` over the other checks of bit `i`. `Lq` starts at
/// `L`. The hard decision is bit `i = 1` when `LQ[i] < 0`, else 0. One pass
/// of these updates is a step. Decoding stops once the hard decision satisfies
/// all checks or after `max_steps` steps.
///
/// This follows liquid-dsp's `fec_sumproduct()` exactly, including its
/// numerical details:
///
/// - `phi` evaluates `tanh` at `x / 2 + 1e-12` (the offset added in double
///   precision, the result rounded to `f32`), so `phi(0)` is about 27.63
///   instead of infinity. Every check-to-bit message therefore has a magnitude
///   of at most 27.63. For `x` above about 19, `tanh` rounds to one and
///   `phi(x)` is zero.
/// - `sign(0)` is taken as -1. This never changes a decision: a zero
///   message makes every other message of its check zero, so the sign only
///   selects +0 or -0.
/// - A check of degree one sends +27.63 to its only bit.
/// - Sums are accumulated in increasing column and row order.
///
/// Because the check messages are bounded, infinite LLRs are accepted and
/// produce no NaN.
///
/// The decoder keeps its message buffers between calls, but each call starts
/// fresh from the given LLRs.
///
/// This is a standalone decoder. [`Fec`](crate::fec::Fec) has no LDPC scheme,
/// and encoding (for example with a generator matrix and
/// [`SparseMatrix::vmul`]) is up to the caller.
///
/// # Example
///
/// Decode a Hamming (7,4) codeword received over BPSK with one weak bit in
/// error:
///
/// ```
/// use yagi::fec::SumProductDecoder;
/// use yagi::matrix::SparseMatrix;
///
/// # fn main() -> yagi::error::Result<()> {
/// #[rustfmt::skip]
/// let h = SparseMatrix::from_array(&[
///     1u8, 0, 1, 0, 1, 0, 1,
///     0,   1, 1, 0, 0, 1, 1,
///     0,   0, 0, 1, 1, 1, 1,
/// ], 3, 7)?;
/// let mut decoder = SumProductDecoder::new(&h)?;
///
/// // codeword 1010101, BPSK maps 0 -> +1 and 1 -> -1, noise variance 0.5
/// let sigma2 = 0.5;
/// let y = [-0.9f32, 1.1, -1.2, 0.8, 0.1, 1.0, -0.7]; // bit 4 received with the wrong sign
/// let llr: Vec<f32> = y.iter().map(|&yi| 2.0 * yi / sigma2).collect();
///
/// let mut c_hat = [0u8; 7];
/// let status = decoder.decode(&llr, &mut c_hat, 10)?;
/// assert!(status.parity_pass);
/// assert_eq!(c_hat, [1, 0, 1, 0, 1, 0, 1]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
#[doc(alias = "fec_sumproduct")]
pub struct SumProductDecoder {
    m: usize,              // number of checks (rows of H)
    n: usize,              // number of code bits (columns of H)
    row_start: Vec<usize>, // edges of check j: row_start[j]..row_start[j+1] [size: m+1]
    edge_col: Vec<usize>,  // code bit of each edge, increasing within a check [size: num edges]
    col_start: Vec<usize>, // edges of bit i: col_edges[col_start[i]..col_start[i+1]] [size: n+1]
    col_edges: Vec<usize>, // edge indices of each bit, increasing check order [size: num edges]
    lq: Vec<f32>,          // bit-to-check messages [size: num edges]
    lr: Vec<f32>,          // check-to-bit messages [size: num edges]
    lc: Vec<f32>,          // channel LLRs [size: n]
    lq_post: Vec<f32>,     // posterior LLRs (LQ) [size: n]
    phi_buf: Vec<f32>,     // phi(|Lq|) for the edges of one check [size: max check degree]
}

impl SumProductDecoder {
    /// Creates a decoder for the parity-check matrix `h`.
    ///
    /// `h` has one row per check and one column per code bit. Its dimensions
    /// are nonzero, which [`SparseMatrix`] already guarantees.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Config`] when a stored entry of `h` holds a value other
    /// than zero or one.
    pub fn new(h: &SparseMatrix<u8>) -> Result<Self> {
        let (m, n) = h.size();
        if m == 0 || n == 0 {
            return Err(Error::Config("matrix dimensions cannot be zero".to_string()));
        }

        // edges in row-major order: increasing column within each check
        let mut row_start = Vec::with_capacity(m + 1);
        let mut edge_col = Vec::new();
        let mut col_degree = vec![0usize; n];
        row_start.push(0);
        for j in 0..m {
            for (i, v) in h.row_entries(j) {
                match v {
                    0 => {}
                    1 => {
                        edge_col.push(i);
                        col_degree[i] += 1;
                    }
                    _ => {
                        return Err(Error::Config(format!(
                            "parity check matrix entry ({},{}) is {}, not binary",
                            j, i, v
                        )))
                    }
                }
            }
            row_start.push(edge_col.len());
        }
        let num_edges = edge_col.len();

        // per-bit edge lists; visiting edges in row-major order keeps each list in
        // increasing check order
        let mut col_start = Vec::with_capacity(n + 1);
        col_start.push(0);
        for i in 0..n {
            col_start.push(col_start[i] + col_degree[i]);
        }
        let mut fill = col_start[..n].to_vec();
        let mut col_edges = vec![0usize; num_edges];
        for (e, &i) in edge_col.iter().enumerate() {
            col_edges[fill[i]] = e;
            fill[i] += 1;
        }

        let max_row_degree = row_start.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);

        Ok(Self {
            m,
            n,
            row_start,
            edge_col,
            col_start,
            col_edges,
            lq: vec![0.0; num_edges],
            lr: vec![0.0; num_edges],
            lc: vec![0.0; n],
            lq_post: vec![0.0; n],
            phi_buf: vec![0.0; max_row_degree],
        })
    }

    /// Returns the parity-check matrix shape as `(checks, code bits)`.
    pub fn size(&self) -> (usize, usize) {
        (self.m, self.n)
    }

    /// Decodes one received word.
    ///
    /// `llr` holds one log-likelihood ratio per code bit (positive favors 0)
    /// and `c_hat` receives the hard-decision code bits, each 0 or 1. Both
    /// have exactly as many elements as the matrix has columns. Runs at least
    /// one and at most `max_steps` steps.
    ///
    /// When decoding does not converge, `c_hat` holds the hard decision of the
    /// last iteration and the status reports `parity_pass == false`.
    ///
    /// # Errors
    ///
    /// - [`Error::Range`] when `llr` or `c_hat` does not have one element per
    ///   column.
    /// - [`Error::Config`] when `max_steps` is zero. This differs from
    ///   liquid-dsp, which in that case keeps iterating until the parity
    ///   checks pass, possibly for 2^32 steps.
    /// - [`Error::Value`] when an LLR is NaN. This differs from liquid-dsp,
    ///   which does not check and silently returns meaningless decisions.
    ///   Infinite LLRs are accepted.
    ///
    /// On error `c_hat` is unchanged.
    pub fn decode(&mut self, llr: &[f32], c_hat: &mut [u8], max_steps: usize) -> Result<SumProductStatus> {
        if llr.len() != self.n || c_hat.len() != self.n {
            return Err(Error::Range(format!(
                "llr ({}) and c_hat ({}) lengths must equal the number of columns ({})",
                llr.len(),
                c_hat.len(),
                self.n
            )));
        }
        if max_steps == 0 {
            return Err(Error::Config("max_steps must be greater than zero".to_string()));
        }
        if llr.iter().any(|x| x.is_nan()) {
            return Err(Error::Value("llr contains NaN".to_string()));
        }

        // initialize Lq with log-likelihood values
        self.lc.copy_from_slice(llr);
        for (lq, &i) in self.lq.iter_mut().zip(&self.edge_col) {
            *lq = self.lc[i];
        }

        let mut steps = 0;
        loop {
            let parity_pass = self.step(c_hat);
            steps += 1;
            if parity_pass || steps == max_steps {
                return Ok(SumProductStatus { parity_pass, steps });
            }
        }
    }

    /// Returns the posterior LLRs (`LQ`) of the last iteration of the last
    /// successful [`Self::decode`] call, one per code bit. All zero before the
    /// first decode.
    pub fn posterior_llr(&self) -> &[f32] {
        &self.lq_post
    }

    // one iteration of the sum-product algorithm; returns whether parity checks
    fn step(&mut self, c_hat: &mut [u8]) -> bool {
        // compute Lr: check-to-bit messages
        for j in 0..self.m {
            let edges = self.row_start[j]..self.row_start[j + 1];
            let phi_buf = &mut self.phi_buf[..edges.len()];
            for (p, &lq) in phi_buf.iter_mut().zip(&self.lq[edges.clone()]) {
                *p = phi(lq.abs());
            }
            // Lr[j,i] = prod sign(Lq[j,i']) * phi(sum phi(|Lq[j,i']|)) over i' != i, the
            // log-domain form of tanh(Lr/2) = prod tanh(Lq/2). As in liquid-dsp:
            //  - sign(0) = -1 (the test is Lq > 0). This never changes a decision: a zero
            //    Lq[j,i'] adds phi(0) = 27.63 to the sum of every other edge of the check,
            //    whose |Lr| = phi(>= 27.63) is then 0, so the sign only picks +0 or -0;
            //  - a check of degree one has empty sum and product, so its only bit gets
            //    +phi(0) = +27.63, the clamped form of the +inf that pins the bit to zero.
            for (k, e) in edges.clone().enumerate() {
                let mut alpha_prod = 1.0f32;
                let mut phi_sum = 0.0f32;
                for (kp, ep) in edges.clone().enumerate() {
                    if kp != k {
                        alpha_prod *= if self.lq[ep] > 0.0 { 1.0 } else { -1.0 };
                        phi_sum += phi_buf[kp];
                    }
                }
                self.lr[e] = alpha_prod * phi(phi_sum);
            }
        }

        // compute next Lq (bit-to-check messages) and LQ (posterior)
        for i in 0..self.n {
            let edges = &self.col_edges[self.col_start[i]..self.col_start[i + 1]];
            for &e in edges {
                let mut lq = self.lc[i];
                for &ep in edges {
                    if ep != e {
                        lq += self.lr[ep];
                    }
                }
                self.lq[e] = lq;
            }

            let mut lq_post = self.lc[i];
            for &e in edges {
                lq_post += self.lr[e];
            }
            self.lq_post[i] = lq_post;

            // compute hard-decoded value
            c_hat[i] = u8::from(lq_post < 0.0);
        }

        // check parity: H * c_hat = 0 (mod 2)
        (0..self.m).all(|j| {
            self.edge_col[self.row_start[j]..self.row_start[j + 1]].iter().fold(0u8, |p, &i| p ^ c_hat[i]) == 0
        })
    }
}

// phi(x) = -ln(tanh(x/2)) for x >= 0, a decreasing self-inverse map with
// phi(0) = +inf and phi(inf) = 0. liquid-dsp evaluates tanhf(x/2.0f + 1e-12): the
// 1e-12 is a double literal, so x/2 is promoted, offset in double precision and
// rounded back to float for tanhf. This keeps phi(0) finite, -ln(1e-12) = 27.631,
// and changes the result only for x below about 3.5e-5. For x above about 19,
// tanhf rounds to one and phi returns -0.0.
fn phi(x: f32) -> f32 {
    let t = ((x / 2.0) as f64 + 1e-12) as f32;
    -t.tanh().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    // parity-check matrix of a test vector
    enum MatrixSource {
        Dense((usize, usize, &'static [u8])),
        Bench(usize), // sumproduct_generate(m), H is m x 2m
    }

    struct SumProductVector {
        name: &'static str,
        h: MatrixSource,
        max_steps: usize,
        llr: &'static [u32],
        parity_pass: bool,
        steps: usize,
        c_hat: &'static [u8],
        posterior: &'static [u32],
    }

    include!("test_data_sumproduct.rs");

    // port of sumproduct_generate() from liquid-dsp src/fec/bench/sumproduct_benchmark.c:
    // half-rate code with G = [I(m) P]^T [n x m] and H = [P^T I(m)] [m x n], n = 2m
    fn sumproduct_generate(m: usize) -> (Vec<u8>, Vec<u8>) {
        let n = 2 * m;
        let mut p = vec![0u8; m];
        let (mut t, mut k) = (0, 2);
        for pi in p.iter_mut() {
            t += 1;
            if t == k {
                t = 0;
                k *= 2;
                *pi = 1;
            }
        }
        let mut g = vec![0u8; m * n];
        let mut h = vec![0u8; m * n];
        for i in 0..m {
            for j in 0..m {
                g[j * m + i] = u8::from(i == j);
                g[j * m + i + m * m] = p[(i + j) % m];
                h[i * n + j + m] = u8::from(i == j);
                h[i * n + j] = p[(i + j) % m];
            }
        }
        (g, h)
    }

    fn matrix(source: &MatrixSource) -> SparseMatrix<u8> {
        match *source {
            MatrixSource::Dense((m, n, values)) => SparseMatrix::from_array(values, m, n).unwrap(),
            MatrixSource::Bench(m) => SparseMatrix::from_array(&sumproduct_generate(m).1, m, 2 * m).unwrap(),
        }
    }

    // H c (mod 2) == 0
    fn is_codeword(h: &SparseMatrix<u8>, c: &[u8]) -> bool {
        let (m, _) = h.size();
        let mut p = vec![0u8; m];
        h.vmul(c, &mut p);
        p.iter().all(|&v| v % 2 == 0)
    }

    fn bpsk_llr(c: &[u8], amplitude: f32) -> Vec<f32> {
        c.iter().map(|&b| if b == 0 { amplitude } else { -amplitude }).collect()
    }

    // Tolerance for comparing against the C reference: an absolute error of
    // `tol * max(1, |want|)`. phi() goes through tanh and ln from the platform
    // math library; liquid-dsp and std both use the C library's tanhf/logf, so on
    // glibc results are bit-exact (max error 0). Another libm may differ by an ulp,
    // and near tanh(x/2) = 1 one ulp of the tanh output (6e-8) moves phi by about
    // 6e-8 absolute; phi(0) = 27.63 has an ulp of 2e-6. 4 epsilon relative to
    // max(1, |phi|) covers both.
    const PHI_TOL: f32 = 4.0 * f32::EPSILON;
    // Posterior LLRs are sums of up to (column degree + 1) terms, iterated at most
    // 10 times; per-message differences of a few ulp of max(1, |value|) accumulate
    // to well under 1e-4 of max(1, |LQ|).
    const POSTERIOR_TOL: f32 = 1e-4;

    fn close(got: f32, want: f32, tol: f32) -> bool {
        if want.is_infinite() || got.is_infinite() {
            return got == want;
        }
        (got - want).abs() <= tol * want.abs().max(1.0)
    }

    #[test]
    fn test_sumproduct_phi_matches_liquid() {
        for &(x, want) in PHI_VECTORS {
            let (x, want) = (f32::from_bits(x), f32::from_bits(want));
            let got = phi(x);
            assert!(!got.is_nan(), "phi({x}) is NaN");
            assert!(close(got, want, PHI_TOL), "phi({x}) = {got}, liquid {want}");
        }
        // clamping behaviour: phi(0) is finite, phi of large values is -0.0
        assert!((phi(0.0) - 27.631021).abs() < 1e-4);
        assert_eq!(phi(-0.0), phi(0.0));
        for x in [20.0, 40.0, 1e30, f32::MAX, f32::INFINITY] {
            assert_eq!(phi(x), 0.0);
            assert!(phi(x).is_sign_negative(), "phi({x}) = {}", phi(x));
        }
        // the offset is visible for small x: phi(1e-12) = -ln(tanh(5e-13 + 1e-12))
        assert!((phi(1e-12) - -(1.5e-12f64.ln() as f32)).abs() < 1e-5);
    }

    // phi through the `libm` crate (a port of musl) instead of the platform C
    // library that std calls. Its distance from phi bounds how far another libm
    // can move phi, which is what PHI_TOL must cover.
    fn phi_libm(x: f32) -> f32 {
        let t = ((x / 2.0) as f64 + 1e-12) as f32;
        -libm::logf(libm::tanhf(t))
    }

    #[test]
    fn test_sumproduct_phi_libm_independent() {
        let mut max_err = 0.0f32;
        let mut x = 0.0f32;
        while x < 40.0 {
            let (a, b) = (phi(x), phi_libm(x));
            assert!(close(a, b, PHI_TOL), "phi({x}): std {a}, libm crate {b}");
            max_err = max_err.max((a - b).abs() / b.abs().max(1.0));
            x = if x < 1e-3 { x * 1.5 + 1e-9 } else { x + 1e-3 };
        }
        println!("sumproduct: max |phi std - phi libm crate| / max(1, |phi|): {max_err:e}");
    }

    #[test]
    fn test_sumproduct_matches_liquid() {
        assert!(SUMPRODUCT_VECTORS.len() > 20);
        let mut max_err = 0.0f32;
        for v in SUMPRODUCT_VECTORS {
            let h = matrix(&v.h);
            let mut decoder = SumProductDecoder::new(&h).unwrap();
            let (_, n) = decoder.size();
            assert_eq!(v.llr.len(), n, "{}", v.name);
            let llr: Vec<f32> = v.llr.iter().map(|&u| f32::from_bits(u)).collect();
            let mut c_hat = vec![0xffu8; n];

            let status = decoder.decode(&llr, &mut c_hat, v.max_steps).unwrap();

            assert_eq!(status.parity_pass, v.parity_pass, "{}: parity", v.name);
            assert_eq!(status.steps, v.steps, "{}: steps", v.name);
            assert_eq!(c_hat, v.c_hat, "{}: c_hat", v.name);
            assert_eq!(is_codeword(&h, &c_hat), status.parity_pass, "{}", v.name);
            for (i, (&got, &want)) in decoder.posterior_llr().iter().zip(v.posterior).enumerate() {
                let want = f32::from_bits(want);
                assert!(!got.is_nan(), "{}: posterior[{i}] is NaN", v.name);
                assert!(close(got, want, POSTERIOR_TOL), "{}: posterior[{i}] = {got}, liquid {want}", v.name);
                if got.is_finite() {
                    max_err = max_err.max((got - want).abs() / want.abs().max(1.0));
                }
            }
        }
        println!("sumproduct: max posterior error vs liquid (relative to max(1,|LQ|)): {max_err:e}");
    }

    // every vector set includes both outcomes, so neither path is untested
    #[test]
    fn test_sumproduct_reference_covers_failure() {
        assert!(SUMPRODUCT_VECTORS.iter().any(|v| v.parity_pass));
        assert!(SUMPRODUCT_VECTORS.iter().any(|v| !v.parity_pass && v.steps == v.max_steps && v.max_steps > 1));
    }

    #[test]
    fn test_sumproduct_hamming74_noiseless_all_codewords() {
        let (m, n, values) = H_HAMMING74;
        let h = SparseMatrix::from_array(values, m, n).unwrap();
        let mut decoder = SumProductDecoder::new(&h).unwrap();
        let mut num_codewords = 0;
        for word in 0u32..(1 << n) {
            let c: Vec<u8> = (0..n).map(|i| ((word >> i) & 1) as u8).collect();
            if !is_codeword(&h, &c) {
                continue;
            }
            num_codewords += 1;
            let mut c_hat = vec![0u8; n];
            let status = decoder.decode(&bpsk_llr(&c, 4.0), &mut c_hat, 10).unwrap();
            assert_eq!(status, SumProductStatus { parity_pass: true, steps: 1 });
            assert_eq!(c_hat, c);
        }
        assert_eq!(num_codewords, 16);
    }

    #[test]
    fn test_sumproduct_bench_code_noiseless_and_weak_errors() {
        for m in [16, 32, 64] {
            let n = 2 * m;
            let (g, hd) = sumproduct_generate(m);
            let g = SparseMatrix::from_array(&g, n, m).unwrap();
            let h = SparseMatrix::from_array(&hd, m, n).unwrap();
            let mut decoder = SumProductDecoder::new(&h).unwrap();
            for seed in 0..8usize {
                let x: Vec<u8> = (0..m).map(|i| (((i * 7 + seed * 13) >> 2) & 1) as u8).collect();
                let mut c = vec![0u8; n];
                g.vmul(&x, &mut c);
                SparseMatrix::wrap_bools(&mut c);
                assert!(is_codeword(&h, &c));

                let mut llr = bpsk_llr(&c, 3.0);
                let mut c_hat = vec![0u8; n];
                let status = decoder.decode(&llr, &mut c_hat, 10).unwrap();
                assert_eq!(status, SumProductStatus { parity_pass: true, steps: 1 });
                assert_eq!(c_hat, c);

                // one weak wrong-sign bit is corrected
                let k = (seed * 5) % n;
                llr[k] = -llr[k] * 0.1;
                let channel: Vec<u8> = llr.iter().map(|&l| u8::from(l < 0.0)).collect();
                assert_ne!(channel, c);
                let status = decoder.decode(&llr, &mut c_hat, 10).unwrap();
                assert!(status.parity_pass, "m={m} seed={seed}");
                assert_eq!(c_hat, c, "m={m} seed={seed}");
            }
        }
    }

    #[test]
    fn test_sumproduct_reports_non_convergence() {
        // a degree-1 check pulls its bit to zero with at most 27.63; a channel LLR of
        // -100 keeps the decision at one, so the check never passes
        let h = SparseMatrix::from_array(&[1u8], 1, 1).unwrap();
        let mut decoder = SumProductDecoder::new(&h).unwrap();
        let mut c_hat = [0u8];
        for max_steps in [1, 2, 25] {
            let status = decoder.decode(&[-100.0], &mut c_hat, max_steps).unwrap();
            assert_eq!(status, SumProductStatus { parity_pass: false, steps: max_steps });
            assert_eq!(c_hat, [1]);
            assert!((decoder.posterior_llr()[0] - (-100.0 + 27.631021)).abs() < 1e-3);
        }
    }

    #[test]
    fn test_sumproduct_extreme_llrs_no_nan() {
        let (m, n, values) = H_HAMMING74;
        let h = SparseMatrix::from_array(values, m, n).unwrap();
        let mut decoder = SumProductDecoder::new(&h).unwrap();
        let mut c_hat = vec![0u8; n];
        let inputs: [[f32; 7]; 4] = [
            [f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, f32::MAX, -f32::MAX, f32::MIN_POSITIVE],
            [f32::NEG_INFINITY; 7],
            [0.0; 7],
            [1e-38, -1e-38, 1e38, -1e38, 0.0, f32::INFINITY, -1.0],
        ];
        for llr in inputs {
            let status = decoder.decode(&llr, &mut c_hat, 20).unwrap();
            assert!(status.steps >= 1 && status.steps <= 20);
            assert!(decoder.posterior_llr().iter().all(|x| !x.is_nan()), "{llr:?}");
            assert!(c_hat.iter().all(|&b| b <= 1));
            assert_eq!(is_codeword(&h, &c_hat), status.parity_pass);
        }
        // all-zero LLRs: every decision is 0 (LQ < 0 is false), a codeword
        let status = decoder.decode(&[0.0; 7], &mut c_hat, 3).unwrap();
        assert_eq!(status, SumProductStatus { parity_pass: true, steps: 1 });
        assert_eq!(c_hat, [0; 7]);
    }

    #[test]
    fn test_sumproduct_decoder_reuse_is_stateless() {
        let h = matrix(&MatrixSource::Bench(16));
        let mut decoder = SumProductDecoder::new(&h).unwrap();
        let noisy = SUMPRODUCT_VECTORS.iter().find(|v| v.name.starts_with("bench_m16") && !v.parity_pass).unwrap();
        let llr: Vec<f32> = noisy.llr.iter().map(|&u| f32::from_bits(u)).collect();
        let mut first = vec![0u8; 32];
        let mut second = vec![0u8; 32];
        let s1 = decoder.decode(&llr, &mut first, noisy.max_steps).unwrap();
        let post1 = decoder.posterior_llr().to_vec();
        let _ = decoder.decode(&[5.0; 32], &mut second, 10).unwrap();
        let s2 = decoder.decode(&llr, &mut second, noisy.max_steps).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(first, second);
        assert_eq!(post1, decoder.posterior_llr());
    }

    #[test]
    fn test_sumproduct_stored_zero_entries_are_not_edges() {
        let (m, n, values) = H_SANDBOX;
        let h = SparseMatrix::from_array(values, m, n).unwrap();
        let mut h_zero = h.clone();
        h_zero.set(0, 7, 0); // stored entry holding zero
        h_zero.set(3, 0, 0);
        let llr = [0.8, 0.8, -3.6, 2.4, 2.0, -4.4, -1.6, -4.8];
        let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
        let sa = SumProductDecoder::new(&h).unwrap().decode(&llr, &mut a, 10).unwrap();
        let mut dz = SumProductDecoder::new(&h_zero).unwrap();
        let sb = dz.decode(&llr, &mut b, 10).unwrap();
        assert_eq!((sa, a), (sb, b));
    }

    #[test]
    fn test_sumproduct_invalid_inputs() {
        // zero dimensions cannot be expressed: SparseMatrix rejects them, as
        // fec_sumproduct() does
        assert!(matches!(SparseMatrix::<u8>::new(0, 8), Err(Error::Config(_))));
        assert!(matches!(SparseMatrix::<u8>::new(4, 0), Err(Error::Config(_))));

        // non-binary entry
        let mut h = SparseMatrix::from_array(&[1u8, 1, 0, 1], 2, 2).unwrap();
        h.set(1, 0, 2);
        assert!(matches!(SumProductDecoder::new(&h), Err(Error::Config(_))));

        let (m, n, values) = H_HAMMING74;
        let h = SparseMatrix::from_array(values, m, n).unwrap();
        let mut decoder = SumProductDecoder::new(&h).unwrap();
        assert_eq!(decoder.size(), (3, 7));
        let llr = [1.0f32; 7];
        let mut c_hat = [7u8; 7];

        assert!(matches!(decoder.decode(&llr[..6], &mut c_hat, 5), Err(Error::Range(_))));
        assert!(matches!(decoder.decode(&[1.0; 8], &mut c_hat, 5), Err(Error::Range(_))));
        assert!(matches!(decoder.decode(&llr, &mut c_hat[..6], 5), Err(Error::Range(_))));
        assert!(matches!(decoder.decode(&llr, &mut [0u8; 8], 5), Err(Error::Range(_))));
        assert!(matches!(decoder.decode(&llr, &mut c_hat, 0), Err(Error::Config(_))));
        let mut nan = llr;
        nan[3] = f32::NAN;
        assert!(matches!(decoder.decode(&nan, &mut c_hat, 5), Err(Error::Value(_))));
        assert_eq!(c_hat, [7; 7], "c_hat unchanged on error");

        // empty check row and unconnected column
        let h = SparseMatrix::from_array(&[1u8, 1, 0, 0, 0, 0], 2, 3).unwrap();
        let mut decoder = SumProductDecoder::new(&h).unwrap();
        let mut c_hat = [0u8; 3];
        let status = decoder.decode(&[2.0, 1.0, -3.0], &mut c_hat, 4).unwrap();
        assert_eq!(status, SumProductStatus { parity_pass: true, steps: 1 });
        assert_eq!(c_hat, [0, 0, 1]);
        assert_eq!(decoder.posterior_llr()[2], -3.0);
    }
}

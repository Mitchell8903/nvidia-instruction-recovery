// Coverage probe: multi-input predicate logic -> PLOP3.LUT (three-predicate
// lookup-table op) and the predicate-producing compare forms that feed it.
//
// PLOP3 only appears when three predicates combine in one expression; ordinary
// two-term conditions fold into ISETP/PSETP instead. Its immediate is a truth table,
// so distinct boolean expressions are what give that field distinct values.

// Three-input predicate combinations -> PLOP3.LUT with several truth tables.
extern "C" __global__ void pred_logic(const int* a, const int* b, const int* c,
                                      int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool p = a[i] > 0, q = b[i] < 0, s = c[i] == 0;
    bool r1 = (p && q) || s;
    bool r2 = (p || !q) && (s ^ p);
    bool r3 = (!p && q) ^ (q && s);
    bool r4 = (p ^ q) | (q & !s);
    bool r5 = !(p | q | s);
    bool r6 = (p & q & s) | (!p & !q & !s);
    out[i] = (r1 ? 1 : 0) + (r2 ? 2 : 0) + (r3 ? 4 : 0)
           + (r4 ? 8 : 0) + (r5 ? 16 : 0) + (r6 ? 32 : 0);
}

// Predicates derived from float and unsigned compares, so the predicate operands
// come from a mix of FSETP/ISETP producers rather than one.
extern "C" __global__ void pred_mixed(const float* f, const unsigned* u,
                                      const int* s, int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool p = f[i] > 1.5f, q = u[i] > 0x8000u, r = s[i] != -1;
    bool t1 = (p && q) || (!r && p);
    bool t2 = (q ^ r) && !p;
    bool t3 = (p || r) ^ (q && r);
    out[i] = (t1 ? 1 : 0) + (t2 ? 2 : 0) + (t3 ? 4 : 0);
}

// Predicate-carrying arithmetic: extended-precision add/sub consume and produce
// predicates, exercising the guard and carry operand fields together.
extern "C" __global__ void pred_carry(const unsigned* a, const unsigned* b,
                                      unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = a[i], y = b[i], carry = 0, acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned lo = x + y + carry;
        carry = (lo < x) ? 1u : 0u;         // carry-out predicate feeding the next add
        acc ^= lo;
        x = y; y = lo;
    }
    out[i] = acc + carry;
}

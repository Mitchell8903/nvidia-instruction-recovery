// Coverage probe: funnel shifts -> SHF.L/R with the .W (wrap) modifier.
//
// Measured gap: SHF.*.W.* was 82% of the held-out miss population on the hashcat
// corpus (bitwise/crypto code). The recovery corpus reached SHF.R.U32.HI and friends
// via ordinary C shifts, but never the wrapping variants, and never SHF.L.W.U32.HI
// with an *immediate* shift amount at all -- and a form is (mnemonic+modifiers,
// operand kinds), so a missing operand-kind combination is a missing form.
//
// So both axes are swept deliberately: the .W modifier comes from __funnelshift_*
// (the _lc/_rc "clamp" forms wrap), and the shift amount is taken once as a
// compile-time constant (imm operand) and once from memory (reg operand). Every
// shift distance is distinct so the shift field sees many values -- identifiability
// scales with the number of *distinct* values, not the sample count.
#include <cstdint>

// Immediate shift distances: one call per distance so each becomes its own imm.
#define FS_IMM(op, lo, hi, k) acc ^= op(lo, hi, k);

// SHF.L.W / SHF.R.W with an IMMEDIATE shift amount (the form hashcat needs most).
extern "C" __global__ void funnel_imm(const uint32_t* a, const uint32_t* b,
                                      uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t lo = a[i], hi = b[i], acc = 0;
    // Distinct constants across the whole 0..31 range, both directions.
    FS_IMM(__funnelshift_lc, lo, hi, 1)   FS_IMM(__funnelshift_rc, lo, hi, 2)
    FS_IMM(__funnelshift_lc, lo, hi, 3)   FS_IMM(__funnelshift_rc, lo, hi, 5)
    FS_IMM(__funnelshift_lc, lo, hi, 7)   FS_IMM(__funnelshift_rc, lo, hi, 11)
    FS_IMM(__funnelshift_lc, lo, hi, 13)  FS_IMM(__funnelshift_rc, lo, hi, 17)
    FS_IMM(__funnelshift_lc, lo, hi, 19)  FS_IMM(__funnelshift_rc, lo, hi, 23)
    FS_IMM(__funnelshift_lc, lo, hi, 29)  FS_IMM(__funnelshift_rc, lo, hi, 30)
    FS_IMM(__funnelshift_l,  lo, hi, 4)   FS_IMM(__funnelshift_r,  lo, hi, 6)
    FS_IMM(__funnelshift_l,  lo, hi, 8)   FS_IMM(__funnelshift_r,  lo, hi, 12)
    FS_IMM(__funnelshift_l,  lo, hi, 16)  FS_IMM(__funnelshift_r,  lo, hi, 20)
    FS_IMM(__funnelshift_l,  lo, hi, 24)  FS_IMM(__funnelshift_r,  lo, hi, 28)
    out[i] = acc;
}

// Same operations with a REGISTER shift amount, and many distinct source registers
// so the operand fields (not just the shift) get minimal pairs.
extern "C" __global__ void funnel_reg(const uint32_t* a, const uint32_t* b,
                                      const uint32_t* s, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t lo = a[i + k], hi = b[i + k], sh = s[i + k];
        acc ^= __funnelshift_lc(lo, hi, sh);
        acc += __funnelshift_rc(hi, lo, sh);
        acc ^= __funnelshift_l(lo, hi, sh);
        acc += __funnelshift_r(hi, lo, sh);
    }
    out[i] = acc;
}

// Rotations: the canonical use of a funnel shift (same value as both halves).
// Hash kernels are built out of these, so they exercise the .HI/.W pairings.
extern "C" __global__ void funnel_rotate(const uint32_t* a, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = a[i], acc = 0;
#pragma unroll
    for (int k = 1; k < 32; k += 3) {
        acc ^= __funnelshift_lc(x, x, k);      // rotate left by k
        acc += __funnelshift_rc(x, x, k);      // rotate right by k
        x += acc;                              // keep each step live
    }
    out[i] = acc;
}

// 64-bit funnel shifts: the wide variants (SHF.*.U64/.S64) with distinct distances.
extern "C" __global__ void funnel_wide(const uint64_t* a, uint64_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = a[i], acc = 0;
    int64_t sx = (int64_t)x;
    acc ^= (x << 3)  | (x >> 61);
    acc ^= (x << 9)  | (x >> 55);
    acc ^= (x << 21) | (x >> 43);
    acc ^= (uint64_t)(sx >> 7);                // arithmetic -> .S64
    acc ^= (uint64_t)(sx >> 33);
    out[i] = acc;
}

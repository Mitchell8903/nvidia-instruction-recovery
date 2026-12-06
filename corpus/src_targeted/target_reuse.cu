// Coverage probe: operand decoration flags -> the per-source `.reuse` bits, varied
// *independently* across source positions.
//
// Measured gap: a form is discarded when a sub-field cannot be placed at a unique
// offset, and the `.reuse` flags are the worst case for that. They sit in adjacent
// control bits (122/123/124 on every architecture measured), and in the recovery
// corpus a form's samples almost always set them *together* — whenever source b is
// reused, source a is too. Perfectly correlated columns are indistinguishable to the
// field search, so e.g. `FFMA.FTZ reg,reg,reg,reg` had feasible offsets [122, 123]
// for its slot-2 flag on sm_86 and was dropped whole: 301,624 held-out instructions,
// 11.8% of matchable, from one form. `sm_80` kept the same form only because one of
// its 24 samples happened to break the correlation.
//
// Unlike every other probe here, the target is not an instruction the source can name.
// `.reuse` is added by ptxas when consecutive issued instructions read the same
// register in the same source position, so the only lever is the *shape of the operand
// sharing*: each kernel below issues a run of same-form instructions that share
// exactly one source position and vary the others, which is the pattern that sets one
// reuse bit while leaving its neighbours clear. That makes this probe best-effort by
// nature — whether the correlation actually breaks is a property of the schedule
// ptxas picks, so it must be verified in the extracted corpus rather than assumed.
//
// Built twice (see build.sh): precise for FFMA/FADD/FMUL, and fast-math for the .FTZ
// forms, which is where the gap was measured.

// Share only source A: consecutive FFMAs read `x` in the first source and differ in
// the other two, so the reuse bit for A is set while B and C stay clear.
extern "C" __global__ void reuse_src_a(const float* a, const float* b, const float* c,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float y = b[i + k], z = c[i + k];
        acc += fmaf(x, y, z);
    }
    out[i] = acc;
}

// Share only source B: `y` is common to consecutive FFMAs, the first and third
// sources differ every time.
extern "C" __global__ void reuse_src_b(const float* a, const float* b, const float* c,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = b[i], acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = a[i + k], z = c[i + k];
        acc += fmaf(x, y, z);
    }
    out[i] = acc;
}

// Share only source C (the addend): the multiplicands differ every time.
//
// The results go to an array rather than an accumulator on purpose. Written as
// `acc += fmaf(x, y, z)` the compiler folds the addition back in and the addend
// becomes the running accumulator -- a register that changes every iteration, so the
// C flag never gets set and its field folds into the template instead. Keeping each
// product live forces `z` to stay in the third source across consecutive issues.
extern "C" __global__ void reuse_src_c(const float* a, const float* b, const float* c,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = c[i], t[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) t[k] = fmaf(a[i + k], b[i + k], z);
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc += t[k] * (float)(k + 1);
    out[i] = acc;
}

// Share A and B but not C, then B and C but not A: the pairwise combinations, so the
// flags are seen set two-at-a-time in *different* pairings rather than always as a
// block.
extern "C" __global__ void reuse_pairs(const float* a, const float* b, const float* c,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], z = c[i], t[12];
#pragma unroll
    for (int k = 0; k < 4; ++k) t[k]     = fmaf(x, y, c[i + k]);   // A,B shared
#pragma unroll
    for (int k = 0; k < 4; ++k) t[k + 4] = fmaf(a[i + k], y, z);   // B,C shared
#pragma unroll
    for (int k = 0; k < 4; ++k) t[k + 8] = fmaf(x, b[i + k], z);   // A,C shared
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) acc += t[k] * (float)(k + 1);
    out[i] = acc;
}

// The same three sharing shapes for the two-source forms (FADD/FMUL/FMNMX), whose
// reuse flags live at the same bits but are exercised by different mnemonics.
extern "C" __global__ void reuse_binary(const float* a, const float* b,
                                        float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float y = b[i + k];
        acc += x + y;                       // FADD, A shared
        acc += x * y;                       // FMUL, A shared
        acc += fminf(x, y) + fmaxf(y, x);   // FMNMX both operand orders
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float w = a[i + k];
        acc += w + b[i];                    // FADD, B shared
        acc += w * b[i];                    // FMUL, B shared
    }
    out[i] = acc;
}

// Integer forms carry the same flags, and their three-source shapes (IMAD/IADD3) are
// where a mis-placed reuse bit would be most expensive elsewhere in the corpus.
extern "C" __global__ void reuse_int(const int* a, const int* b, const int* c,
                                     int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = a[i], y = b[i], z = c[i], acc = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        acc += x * b[i + k] + c[i + k];     // IMAD, A shared
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        acc += a[i + k] * y + c[i + k];     // IMAD, B shared
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        acc += a[i + k] * b[i + k] + z;     // IMAD, C shared
    }
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        acc += a[i + k] + b[i + k] + z;     // IADD3, C shared
    }
    out[i] = acc;
}

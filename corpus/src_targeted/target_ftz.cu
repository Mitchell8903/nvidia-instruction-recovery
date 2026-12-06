// Coverage probe: flush-to-zero float math -> FFMA.FTZ / FMUL.FTZ / FADD.FTZ /
// FMNMX.FTZ / FSETP.*.FTZ / FRND.FTZ across every operand kind.
//
// Measured gap: .FTZ variants were 74% of the held-out miss population on the
// blender corpus and 36% on llama. Both are compiled with fast-math, which makes
// *every* float op carry .FTZ -- and .FTZ is part of the mnemonic, so those are
// entirely separate forms from the precise ones the recovery corpus contains.
//
// This file is built with -ftz=true (see build.sh). The existing fast-math build of
// target_float already produced FFMA.FTZ with register operands, yet FFMA.FTZ was
// still the single largest miss: the missing part is the *operand-kind* axis. So
// each operation is written three ways -- both sources from memory (reg, reg), one
// source a literal (reg, imm), and one source a kernel parameter (reg, cbank, since
// parameters live in constant bank 0) -- because each is its own form.
__constant__ float c_scale[8] = {1.5f, -2.25f, 3.75f, 0.125f,
                                 -7.5f, 11.25f, 0.03125f, -64.0f};

// (reg, reg): both operands loaded from memory.
extern "C" __global__ void ftz_reg(const float* a, const float* b, const float* c,
                                   float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = a[i + k], y = b[i + k], z = c[i + k];
        acc = fmaf(x, y, acc);              // FFMA.FTZ
        acc += x * y;                       // FMUL.FTZ + FADD.FTZ
        acc += fminf(x, z) + fmaxf(y, z);   // FMNMX.FTZ
        acc += (x < y) ? z : -z;            // FSETP.*.FTZ + FSEL
    }
    out[i] = acc;
}

// (reg, imm): literal operands, each distinct so the immediate field gets values.
extern "C" __global__ void ftz_imm(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], acc = 0.0f;
    acc = fmaf(x, 1.5f, 0.25f);
    acc = fmaf(acc, -2.75f, 3.5f);
    acc = fmaf(acc, 0.125f, -8.25f);
    acc = fmaf(acc, 16.5f, 0.0625f);
    acc += x * 5.25f;
    acc += x * -0.75f;
    acc = fminf(acc, 100.5f);
    acc = fmaxf(acc, -100.5f);
    acc += (x > 2.5f) ? 1.25f : -1.25f;
    acc += truncf(x) + floorf(x) + ceilf(x) + rintf(x);   // FRND.FTZ.*
    out[i] = acc;
}

// (reg, cbank): kernel parameters and __constant__ memory both read constant bank 0,
// so a scalar parameter used as a float operand renders as c[0][...].
extern "C" __global__ void ftz_cbank(const float* a, float k0, float k1, float k2,
                                     float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], acc = 0.0f;
    acc = fmaf(x, k0, k1);                  // FFMA.FTZ with a constant-bank source
    acc = fmaf(acc, k1, k2);
    acc += x * k2;
    acc += fminf(x, k0) + fmaxf(x, k1);
    acc += (x < k2) ? k0 : k1;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf(acc, c_scale[j], x);
    out[i] = acc;
}

// Negated / absolute-value operands: the decoration flags on a .FTZ form are their
// own sub-fields, and they only localize if both polarities appear.
extern "C" __global__ void ftz_negabs(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], acc = 0.0f;
    acc = fmaf(-x, y, acc);
    acc = fmaf(x, -y, acc);
    acc = fmaf(-x, -y, acc);
    acc += fabsf(x) * y;
    acc += -fabsf(x) * fabsf(y);
    acc += fmaxf(fabsf(x), -y);
    out[i] = acc;
}

// Transcendental approximations, which fast-math also routes through MUFU.
extern "C" __global__ void ftz_mufu(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float acc = __frcp_rn(x) + __fsqrt_rn(x) + rsqrtf(x);
    acc += __sinf(x) + __cosf(x) + __expf(x) + __logf(x);
    acc += x / (x + 1.0f);                  // division -> MUFU.RCP + FFMA.FTZ chain
    out[i] = acc;
}

// MUFU.TANH and FMNMX.FTZ specifically, at volume.
//
// Measured gap: both were recovered from a handful of samples -- MUFU.TANH from 2,
// FMNMX.FTZ from 20 -- and both were then discarded because a sub-field had no unique
// offset (MUFU.TANH's *destination register*, FMNMX's predicate-operand `!`). A field
// is identified by the number of *distinct values* seen in it, not by how often the
// form appears, so the fix is many instances writing different registers rather than
// more copies of the same one. The unrolled chain below keeps each result live, which
// is what forces the scheduler to spread them across registers.
extern "C" __global__ void ftz_tanh_minmax(const float* a, const float* b, float k0,
                                           float k1, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float t[8], m[8], p[8], q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        t[k] = tanhf(a[i + k]);             // MUFU.TANH, distinct destinations
        // Both polarities of the min/max selector, which is the predicate operand's
        // `!` bit -- it only localizes if both appear with varied registers.
        m[k] = fminf(a[i + k], b[i + k]) + fmaxf(b[i + k], a[i + k]);
        // The same selector on the other two operand kinds: a kernel parameter reads
        // constant bank 0, and a literal is an immediate. Each is its own form, and
        // both were recovered from too few samples to place the flag.
        //
        // Each constant is used for *both* polarities on purpose. Pairing one constant
        // with min and a different one with max makes the operand's own bits track the
        // selector -- the bank offset for the parameter form, the sign bit for the
        // literal one -- and the flag then has no unique placement, which is the same
        // correlation failure this file exists to avoid.
        p[k] = fminf(a[i + k], k0) + fmaxf(b[i + k], k0)
             + fminf(a[i + k], k1) + fmaxf(b[i + k], k1);
        q[k] = fminf(a[i + k], 2.5f) + fmaxf(b[i + k], 2.5f)
             + fminf(a[i + k], -3.75f) + fmaxf(b[i + k], -3.75f);
    }
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) acc += t[k] * m[k] + p[k] - q[k];
    out[i] = acc;
}

// Targeted sm_120 coverage probe: single-precision (FP32) arithmetic, min/max,
// select, and transcendentals. Covers FADD / FMUL / FFMA / FMNMX / FSETP / FSEL and
// the MUFU family (sin/cos/ex2/lg2/rcp/rsq/sqrt). Compiled twice by the build script
// (default and --use_fast_math) so both the precise and .FTZ/approx variants
// (FADD.FTZ, FFMA.FTZ, MUFU.*) enter the corpus.
extern "C" __global__ void flt_arith(const float* a, const float* b, const float* c,
                                     float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], z = c[i];
    float r = fmaf(x, y, z);            // FFMA
    r = r + x * y - z;                  // FADD / FMUL
    r = r * 3.0f + 0.25f;               // immediate operands
    out[i] = fmaxf(fminf(r, x), y);     // FMNMX
}

extern "C" __global__ void flt_transcend(const float* a, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    // MUFU.{SIN,COS,EX2,LG2,RCP,RSQ,SQRT}
    float r = __sinf(x) + __cosf(x);
    r += __expf(x) - __logf(fabsf(x) + 1.0f);
    r += rsqrtf(fabsf(x) + 1.0f) + sqrtf(fabsf(x));
    r += 1.0f / x;
    out[i] = r;
}

extern "C" __global__ void flt_cmp_sel(const float* a, const float* b,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i];
    float r = (x > y) ? fmaf(x, y, 1.0f) : x - y;   // FSETP + FSEL
    r = fmaxf(r, 0.0f);                              // relu (FMNMX with imm)
    out[i] = copysignf(r, y);                        // sign manipulation
}

// Targeted sm_120 coverage probe: double-precision (FP64). Covers DADD / DMUL /
// DFMA / DSETP / DMNMX and the FP64 transcendental helpers (MUFU.RCP64H, sqrt/rsqrt),
// which the FP16/FP32-heavy ML corpus barely exercises.
extern "C" __global__ void dbl_arith(const double* a, const double* b,
                                     const double* c, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = a[i], y = b[i], z = c[i];
    double r = fma(x, y, z);            // DFMA
    r = r + x * y - z;                  // DADD / DMUL
    r = r * 2.0 + 0.5;                  // immediate operands
    out[i] = fmax(fmin(r, x), y);       // DMNMX
}

extern "C" __global__ void dbl_cmp_sel(const double* a, const double* b,
                                       double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = a[i], y = b[i];
    double r = (x > y) ? x * y : x + y;         // DSETP + select
    r = (x == y || x < 0.0) ? fma(x, x, y) : r; // DSETP.OR
    out[i] = r;
}

extern "C" __global__ void dbl_transcend(const double* a, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = a[i];
    double r = sqrt(x) + rsqrt(x);      // MUFU.RCP64H-assisted sqrt/rsqrt
    r += 1.0 / x;                       // FP64 reciprocal
    out[i] = r;
}

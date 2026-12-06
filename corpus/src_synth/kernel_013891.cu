// task: Float 1D Inverse Daubechies Wavelet Transform (IDWT, 4-tap filter)
// injection_type: safe

// args:   x[]: input signal array of floats
// bounds: n must be a power of 2
// launch: grid_size = (n / blockDim.x) + 1; block_size = min(1024, n)
extern "C" __global__ void kernel_entry(float* x, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    float a0, a1, a2, a3;
    a0 = 0.5f * (x[idx] + x[(idx + 1) % n]);
    a1 = -0.5f * (-x[idx] + x[(idx + 1) % n]);
    a2 = 0.5f * (x[idx] - x[(idx + 1) % n]);
    a3 = -0.5f * (-x[idx] - x[(idx + 1) % n]);

    x[idx] = 0.5f * (a0 - a1);
    x[(idx + n / 2) % n] = 0.5f * (a2 + a3);
}

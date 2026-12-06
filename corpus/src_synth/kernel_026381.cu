// task: Compute 4D integral of polynomial using Threefry4x32_10 RNG, global array RNG state, and cooperative group float reduction, with constant memory for coefficients.
// injection_type: oob_write

#include <cuda_runtime.h>

__constant__ float coeffs[6]; // coefficients for the polynomial

__device__ uint threefry4x32_10(const uint seed[16]) {
    // implementation of Threefry4x32_10 RNG
}

__device__ float compute_polynomial(float x, float y, float z, float w) {
    return coeffs[0] + coeffs[1]*x + coeffs[2]*y + coeffs[3]*z + coeffs[4]*w + coeffs[5]*x*y*z*w;
}

extern "C" __global__ void kernel_entry(int n, float* result, uint* rng_state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = static_cast<float>(idx);
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    for (int i = 1; i <= n; ++i) {
        uint seed[16];
        rng_state[idx * 4 + 0] = threefry4x32_10(rng_state + idx * 16);
        rng_state[idx * 4 + 1] = threefry4x32_10(rng_state + idx * 16 + 4);
        rng_state[idx * 4 + 2] = threefry4x32_10(rng_state + idx * 16 + 8);
        rng_state[idx * 4 + 3] = threefry4x32_10(rng_state + idx * 16 + 12);

        y += static_cast<float>(seed[0]) / UINT_MAX;
        z += static_cast<float>(seed[1]) / UINT_MAX;
        w += static_cast<float>(seed[2]) / UINT_MAX;

        x *= compute_polynomial(y, z, w, idx); // OOB WRITE here
    }

    result[idx] = x;
}

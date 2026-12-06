// task: Compute overlap matrix elements from primitive Gaussians (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n: number of Gaussians, p: pointer to Gaussian coefficients, q: pointer to exponents, r: pointer to centers, s: pointer to overlap matrix elements
// bounds: n > 0, p is a float array with at least 3*n elements (coeffs), q is a float array with at least n elements (exponents), r is a float array with at least 3*n elements (centers), s is a float array with at least n*n elements
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y == 1

extern "C" __global__ void kernel_entry(int n, const float* p, const float* q, const float* r, float* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < n; ++j) {
        long long idx = i * n + j;
        if (idx >= n * n) continue;

        float result = 0.0f;
        // Compute overlap integral here
        // Example: s[idx] = some_overlap_calculation(p, q, r[i], r[j]);
        s[idx] = result;  // WAW data race vulnerability injected here
    }
}

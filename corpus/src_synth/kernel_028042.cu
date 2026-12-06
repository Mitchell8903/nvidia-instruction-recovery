// task: Additive synthesis with dynamically changing partial amplitudes (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   out - output buffer, a - amplitudes, b - coefficients, n - number of elements
// bounds: 0 <= i < n for all accesses to out, a, and b
// launch: grid stride loop with n elements

__device__ float add(float x, float y) {
    return x + y;
}

extern "C" __global__ void kernel_entry(float* out, const float* a, const float* b, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = 0.0f; // Removed the atomic operation
        for (int j = 0; j < n; ++j) {
            out[i] = add(out[i], a[j] * b[j]); // Removed the atomic operation
        }
    }
}

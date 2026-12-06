// task: Linear Prediction Cepstral Coefficient (LPCC) - Levinson-Durbin algorithm (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array of floats, length n+1
// bounds: 0 <= i < n, 0 <= j < min(i+1, n)
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x

__device__ float dot_product(float* a, int i, int j) {
    float sum = 0.0f;
    for (int k = 0; k <= min(i, j); ++k) {
        sum += a[i] * a[j - k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* a, int n, float* r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        for (int j = 0; j <= i; ++j) {
            // Inject WAW data race by removing the if (j == 0) guard
            r[j] = dot_product(a, i, n);
        }
    }
}

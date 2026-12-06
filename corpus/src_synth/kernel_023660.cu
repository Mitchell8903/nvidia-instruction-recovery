// task: 2D Chebyshev spectral differentiation for 1st derivative (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u - input array of floats, size (m+1)x(n+1)
// bounds: m > 0, n > 0
// launch: m+2 threads per block, ceil((n+1)/32) blocks per grid

__device__ float chebyshev_poly(float x, int k) {
    if (k == 0) return 1.0f;
    if (k == 1) return x;
    float ck = cos(k * M_PI / 2);
    float ck_1 = cos((k - 1) * M_PI / 2);
    float ck_2 = cos((k - 2) * M_PI / 2);
    return 2 * x * ck - 4 * ck_1 * ck + ck_2;
}

__device__ float chebyshev_derivative(float x, int k) {
    if (k == 0) return 0.0f;
    if (k == 1) return 1.0f;
    float ck = cos(k * M_PI / 2);
    float ck_1 = cos((k - 1) * M_PI / 2);
    float ck_2 = cos((k - 2) * M_PI / 2);
    return k * (2 * ck - ck_1);
}

extern "C" __global__ void kernel_entry(float* u, float* du, int m, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = (float)idx / n;
        float sum = 0.0f;
        for (int k = 1; k <= m; ++k) {
            sum += chebyshev_derivative(x, k) * u[(m+1)*((m+1)*idx + k)];
        }
        du[idx] = -2 * M_PI / n * sum; // Removed __syncthreads() here
    }
}

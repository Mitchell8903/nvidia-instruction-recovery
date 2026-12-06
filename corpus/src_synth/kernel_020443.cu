// task: Generate quadrature points and weights for DFT numerical integration on a grid, float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N (number of points), x (output array for points), w (output array for weights)
// bounds: N must be power of 2, 1 <= N <= 1024
// launch: grid size is (N/32), block size is 32

__device__ float sinc(float x) {
    if (x == 0.0f) return 1.0f;
    return sin(x) / x;
}

extern "C" __global__ void kernel_entry(int N, float* x, float* w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float k = static_cast<float>(2.0 * M_PI / N);
    x[idx] = cos(k * idx);

    // Calculate weights
    float sum_w = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum_w += sinc(M_PI * (idx - i)) * sinc(M_PI * (i - idx));
    }
    w[idx] = sum_w / N;

    // Removed __syncthreads()
}

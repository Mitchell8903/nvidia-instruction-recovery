// task: Layer normalization for float32 using warp-level reduction for mean/variance
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input data [N][C], y: output data [N][C], gamma: scale [C], beta: shift [C]
// bounds: N > 0, C > 0, blockIdx.x, threadIdx.x are valid indices within [0..N-1] and [0..C-1] respectively
// launch: 1D grid with size equal to the number of channels C

extern "C" __global__ void kernel_entry(float* x, float* y, float* gamma, float* beta, int N, int C) {
    const int n = blockIdx.x;
    const int c = threadIdx.x;

    if (c >= C) return;

    __shared__ float mean_shared[32];
    __shared__ float var_shared[32];

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = n * C + c; i < N * C; i += blockDim.x) {
        float val = x[i];
        sum += val;
        sum_sq += val * val;
    }

    mean_shared[threadIdx.x] = sum / N;
    var_shared[threadIdx.x] = sum_sq / N - mean_shared[threadIdx.x] * mean_shared[threadIdx.x];

    __syncthreads();

    // Warp-level reduction for mean and variance
    if (threadIdx.x < C) {
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                mean_shared[threadIdx.x] += mean_shared[threadIdx.x + s];
                var_shared[threadIdx.x] += var_shared[threadIdx.x + s];
            }
            __syncthreads();
        }
    }

    float mean = mean_shared[0] / C;
    float var = var_shared[0] / C;

    if (threadIdx.x == 0) {
        y[n * C + c] = gamma[c] * (x[n * C + c] - mean) / sqrt(var + 1e-5f) + beta[c];
    }
}

// task: Calculate the sum of positive values in an array of payoffs (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_payoffs - input array of payoffs (positive or negative)
// bounds: N >= 1, stride >= 1
// launch: <<<gridSize, blockSize>>> with gridSize * blockSize >= N
extern "C" __global__ void kernel_entry(float* d_payoffs, int N) {
    extern __shared__ float shared_sum[];
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        if (d_payoffs[idx] > 0.0f) {
            shared_sum[threadIdx.x] = d_payoffs[idx];
        } else {
            shared_sum[threadIdx.x] = 0.0f;
        }
    } else {
        shared_sum[threadIdx.x] = 0.0f;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        // Removed __syncthreads() here
    }

    if (threadIdx.x == 0) {
        atomicAdd(d_payoffs, shared_sum[0]);
    }
}

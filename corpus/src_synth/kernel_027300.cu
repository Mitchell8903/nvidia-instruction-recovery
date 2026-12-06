// task: Compute Mean Squared Error (MSE) for block-level quantization error (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   target: pointer to target values (const float*), prediction: pointer to predicted values (const float*), n: number of elements (int)
// bounds: target and prediction are valid for 0 <= i < n, n > 0
// launch: grid size = ceil(n / blockDim.x), block size = min(blockDim.x, n)

extern "C" __global__ void kernel_entry(const float* target, const float* prediction, int n, float* mse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    __shared__ float shared_mse[128];
    int tid = threadIdx.x;
    shared_mse[tid] = 0.0f;

    for (; idx < n; idx += gridDim.x * blockDim.x) {
        float diff = target[idx] - prediction[idx];
        shared_mse[tid] += diff * diff;
    }

    // Removed __syncthreads() here to introduce the race
    // int blockSize = blockDim.x;
    // while (blockSize > 1) {
    //     if (tid < blockSize / 2) {
    //         shared_mse[tid] += shared_mse[tid + blockSize / 2];
    //     }
    //     __syncthreads();
    //     blockSize /= 2;
    // }

    if (tid == 0) {
        atomicAdd(mse, shared_mse[0]);
    }
}

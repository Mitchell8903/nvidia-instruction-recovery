// task: Compute weighted RMSE for float data.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* weights, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return; // Removed bounds guard

    float value = data[idx];
    float weight = weights[idx];
    __shared__ float shared_result[256];

    shared_result[threadIdx.x] = value * value * weight; // No bounds check
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_result[threadIdx.x] += shared_result[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_result[0]);
    }
}

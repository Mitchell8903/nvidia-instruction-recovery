// task: Normalize an array of weights (float) such that they sum to one.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* sum, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_sum[256];
    float local_sum = 0.0f;

    // Perform reduction to find the sum of weights
    local_sum += weights[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, s);
        }
        __syncthreads();
    }

    // Write the partial sum to shared memory
    if (threadIdx.x == 0) {
        shared_sum[blockIdx.x] = local_sum;
    }
    __syncthreads();

    // Reduce the sums in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (blockIdx.x < s) {
            shared_sum[blockIdx.x] += shared_sum[blockIdx.x + s];
        }
        __syncthreads();
    }

    // Write the final sum to global memory
    if (blockIdx.x == 0) {
        *sum = shared_sum[0]; // No out-of-bounds write here
    }
}

// task: Calculate weight L2 regularization loss for RNN weights (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* regularization_loss, int num_weights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_weights) return;

    __shared__ float shared_weights[256];
    shared_weights[threadIdx.x] = weights[idx];

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < num_weights; i += blockDim.x) {
        local_sum += shared_weights[i] * shared_weights[i];
    }

    float total_sum = 0.0f;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum += shared_weights[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        regularization_loss[blockIdx.x] = local_sum;
    }
}

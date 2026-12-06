// task: Apply weight decay to gradients (grad += lambda * weight)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grad (float pointer): gradients to update
//         weight (float pointer): weights used in the computation
//         lambda (float): decay factor
// bounds: gridDim.x * blockDim.x elements in grad and weight
// launch: 1 block with gridDim.x threads

extern "C" __global__ void kernel_entry(float* grad, const float* weight, float lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        atomicAdd(&grad[idx], lambda * weight[idx]);
        __syncthreads(); // Missing barrier
    }
}

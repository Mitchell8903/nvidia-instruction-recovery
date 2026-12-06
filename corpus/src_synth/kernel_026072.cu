// task: Update parameters for Amortized Variational Inference (float, gradients from NN)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void update_param(float& param, float grad) {
    param -= grad;
}

extern "C" __global__ void kernel_entry(float* params, float* grads, int num_params) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < num_params) {
        // Remove the sync thread to introduce raw data race
        update_param(params[index], grads[index]);
    }
}

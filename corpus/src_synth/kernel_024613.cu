// task: Update learning rate using exponential decay schedule (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float exp_decay(float lr, int iter, float decay_factor) {
    return lr * pow(decay_factor, iter);
}

extern "C" __global__ void kernel_entry(float* lr_ptr, int iter, float decay_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 1) { // Ensure only one thread updates the learning rate
        __shared__ float shared_lr[1];
        shared_lr[0] = exp_decay(*lr_ptr, iter, decay_factor);
        
        if (threadIdx.x == 0) {
            *lr_ptr = shared_lr[0];
        }
    }
}

// task: Fused SGD update with gradient clipping
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dev_params (pointer to array of floats), dev_grads (pointer to array of floats), clip_norm (float), learning_rate (float)
// bounds: length of dev_params and dev_grads must be the same, positive clip_norm and learning_rate
// launch: gridDim.x * blockDim.x == length of dev_params

extern "C" __global__ void kernel_entry(float* dev_params, float* dev_grads, float clip_norm, float learning_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int len = static_cast<int>(blockDim.x * gridDim.x);

    __shared__ float shared_grad[256];
    if (idx < len) {
        float grad = dev_grads[idx];
        float norm = fmaxf(fabsf(grad), 1e-8f);
        if (norm > clip_norm) {
            grad *= clip_norm / norm;
        }
        shared_grad[threadIdx.x] = learning_rate * grad;
    }

    // Removed __syncthreads() here to introduce WAR data race

    if (idx < len) {
        dev_params[idx] += shared_grad[threadIdx.x];
    }
}

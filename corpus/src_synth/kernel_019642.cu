// task: Compute gradient of error w.r.t. all parameters (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_error, float* d_params, int n_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n_params)) {
        return;
    }

    float error = d_error[0];
    float param = d_params[idx];

    // Compute gradient
    float grad = 2.0f * error * param;

    // Write back the gradient to shared memory
    __shared__ float s_grads[256];
    s_grads[threadIdx.x] = grad;
    
    // Sum up gradients in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_grads[threadIdx.x] += s_grads[threadIdx.x + s];
        }
    }

    __syncthreads(); // Missing synchronization barrier

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        d_params[idx] = s_grads[0];
    }
}

// task: Compute GRU reset gate (r_t = sigmoid(W_xr * x_t + W_hr * h_{t-1} + b_r)) for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const float* W_xr, float* h_out,
    const float* W_hr, const float* h_prev,
    const float* b_r, int t) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 1) { // Assuming 1-element vectors for simplicity
        __shared__ float shared_h_prev[1];
        shared_h_prev[threadIdx.x] = h_prev[idx];
        
        // Removed the syncthreads here to introduce WAR race
        // __syncthreads();
        
        float r_t = sigmoid(W_xr[idx] * h_out[idx] + W_hr[idx] * shared_h_prev[0] + b_r[idx]);
        h_out[idx] = r_t;
    }
}

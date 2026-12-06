// task: Update GRU hidden state (h_t = (1 - z_t) * h_{t-1} + z_t * h~_t) for half.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float gru_update(float h_tm1, float z_t, float h_tilde_t) {
    return (1.0f - z_t) * h_tm1 + z_t * h_tilde_t;
}

extern "C" __global__ void kernel_entry(
    char* h_tm1_ptr,
    char* z_t_ptr,
    char* h_tilde_t_ptr,
    float* h_t_ptr,
    int batch_size,
    int hidden_size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(batch_size * hidden_size)) {
        float h_tm1 = *(reinterpret_cast<float*>(h_tm1_ptr + idx));
        float z_t = *(reinterpret_cast<float*>(z_t_ptr + idx));
        float h_tilde_t = *(reinterpret_cast<float*>(h_tilde_t_ptr + idx));
        
        float h_t = gru_update(h_tm1, z_t, h_tilde_t);
        
        *(reinterpret_cast<float*>(h_t_ptr + idx)) = h_t;
    }
}

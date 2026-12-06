// task: Update LSTM cell state (c_t = f_t * c_{t-1} + i_t * g_t) for half.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   c_t_ptr: output cell state, f_t_ptr: forget gate values, c_tm1_ptr: previous cell state, i_t_ptr: input gate values, g_t_ptr: candidate cell values, n: number of elements
// bounds: c_t_ptr and friends are valid pointers with at least n elements each.
// launch: Grid stride loop for thread safety

extern "C" __global__ void kernel_entry(float* c_t_ptr, const float* f_t_ptr, const float* c_tm1_ptr, const float* i_t_ptr, const float* g_t_ptr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        __shared__ float shared_c_tm1[256];
        shared_c_tm1[threadIdx.x] = c_tm1_ptr[idx];
        
        float f_t = f_t_ptr[idx];
        float i_t = i_t_ptr[idx];
        float g_t = g_t_ptr[idx];
        float c_t = f_t * shared_c_tm1[threadIdx.x] + i_t * g_t;

        __syncthreads();
        c_t_ptr[idx] = c_t;
    }
}

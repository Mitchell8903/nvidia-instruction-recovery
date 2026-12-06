// task: Multi-headed attention output calculation (Softmax@V) for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   V - input tensor of shape [heads, seq_len, dim]
// bounds: heads > 0, seq_len > 0, dim > 0
// launch: gridDim.x = heads * seq_len, blockDim.x = dim

extern "C" __global__ void kernel_entry(float* V) {
    const int head_idx = blockIdx.x / blockDim.x;
    const int seq_len = blockDim.y;
    const int dim = blockDim.z;

    const long long idx = static_cast<long long>(threadIdx.x) + static_cast<long long>(blockIdx.x) * blockDim.x +
                         static_cast<long long>(blockIdx.y) * gridDim.x * blockDim.x;
    
    if (idx < head_idx * seq_len * dim) {
        float* v_ptr = V + idx;
        __shared__ float max_val;

        // Find the maximum value in each sequence
        if (threadIdx.x == 0) {
            max_val = -1e9f; // Initialize with a very small number
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < dim; ++i) {
            max_val = fmaxf(max_val, v_ptr[i]);
        }

        // Remove the second syncthreads here
        // __syncthreads();
        
        float exp_sum = 0.0f;
        // Compute the sum of exponentials
        #pragma unroll
        for (int i = 0; i < dim; ++i) {
            exp_sum += expf(v_ptr[i] - max_val);
        }

        __syncthreads();
        
        // Normalize by the sum of exponentials and write back to V
        #pragma unroll
        for (int i = 0; i < dim; ++i) {
            v_ptr[i] = expf(v_ptr[i] - max_val) / exp_sum;
        }
    }
}

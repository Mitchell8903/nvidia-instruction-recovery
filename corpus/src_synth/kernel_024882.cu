// task: Compute histogram of residuals (integer bin counts from float values).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   res_ptr [input] pointer to array of residuals
// bounds: num_residuals > 0, bin_count > 0, 0 <= min_residual <= max_residual
// launch: grid_size * block_size >= num_residuals
extern "C" __global__ void kernel_entry(const float* res_ptr, int* bin_counts, int num_residuals, int bin_count, float min_residual, float max_residual) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id < num_residuals) {
        float residual = res_ptr[global_id];
        int bin_index = static_cast<int>((residual - min_residual) / (max_residual - min_residual) * (bin_count - 1));
        
        if (bin_index >= 0 && bin_index < bin_count) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            atomicAdd(&bin_counts[bin_index], 1);
        }
    }
}

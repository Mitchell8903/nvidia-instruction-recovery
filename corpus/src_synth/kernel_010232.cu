// task: Filter out paths with NaN or Inf values (float) using __isnanf and __isinf.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   path_data: pointer to array of float values representing paths, 
//         path_count: number of elements in path_data,
//         result_mask: output mask indicating which indices are valid (0 or 1)
// bounds: path_count is positive, path_data and result_mask have the same length
// launch: grid-stride loop with blockIdx.x * blockDim.x + threadIdx.x iterating over all indices

__device__ __forceinline__ bool isValid(float value) {
    return !(__isnanf(value) || __isinf(value));
}

extern "C" __global__ void kernel_entry(const float* path_data, int path_count, char* result_mask) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < path_count) {
        result_mask[idx] = isValid(path_data[idx]); // Removed __syncthreads()
    }
}

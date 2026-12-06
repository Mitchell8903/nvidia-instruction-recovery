// task: Sparse Dense layer forward pass (CSR input) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dot_product(const float* dense_vec, const float* sparse_vec, int non_zero_count, const char* indices) {
    float result = 0.0f;
    for (int i = 0; i < non_zero_count; ++i) {
        int idx = indices[i];
        result += dense_vec[idx] * sparse_vec[idx];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* dense_data, const float* sparse_data, const char* indices, const char* row_ptr, int num_rows, int non_zero_count_per_row) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float result = 0.0f;
        for (int i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
            int idx = indices[i];
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            result += dense_data[idx] * sparse_data[idx];
        }
        // Store the result in a global memory or shared memory if needed
    }
}

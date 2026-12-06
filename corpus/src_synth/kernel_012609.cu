// task: Mask sparse matrix non-zeros based on value range (CSR, float, zero out values)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to float values in CSR format, nnz - number of non-zero elements, threshold_low - lower bound, threshold_high - upper bound
// bounds: nnz >= 0
// launch: gridDim.x * blockDim.x >= nnz

__device__ void mask_sparse_matrix(float* data, int nnz, float threshold_low, float threshold_high) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        if (!(data[idx] >= threshold_low && data[idx] <= threshold_high)) {
            __syncthreads(); // Missing sync barrier
            data[idx] = 0.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float* data, int nnz, float threshold_low, float threshold_high) {
    mask_sparse_matrix(data, nnz, threshold_low, threshold_high);
}

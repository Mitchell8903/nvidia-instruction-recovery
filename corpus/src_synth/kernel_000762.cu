// task: CSR SpMV with __vadd4 for int8 quantized input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_col: column indices of the CSR matrix, A_val: values of the CSR matrix, y_in: input vector, y_out: output vector
// bounds: A_col and A_val must be valid CSR format with non-negative indices. y_in and y_out must have at least num_rows elements.
// launch: gridDim.x * blockDim.x >= num_rows

__device__ __forceinline__ int clamp(int val, int min_val, int max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(const int* A_col, const char* A_val, const int* y_in, int* y_out, int num_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= num_rows) return;

    int sum = 0;
    for (int j = A_col[row]; j < A_col[row + 1]; ++j) {
        const char val = A_val[j];
        const int index = clamp(y_in[val], 0, num_rows); // Removed -1 from the clamp function
        __syncthreads();
        sum += y_out[index];
        __syncthreads();
    }
    
    y_out[row] = sum;
}

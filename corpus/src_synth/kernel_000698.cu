// task: Count non-zero elements in a CSR matrix (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ptr: row pointers of the CSR matrix (int*), val: values of the CSR matrix (int*), n_rows: number of rows in the matrix (int)
// bounds: ptr points to an array of length n_rows + 1, val is at least as long as ptr[n_rows]
// launch: grid stride loop over rows

__device__ int count_non_zero(int i, const int* ptr, const int* val) {
    __shared__ int shared_val[256];
    int count = 0;
    for (int j = ptr[i]; j < ptr[i + 1]; ++j) {
        shared_val[threadIdx.x] = val[j];
        if (shared_val[threadIdx.x] != 0) {
            __syncthreads();
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int* result, const int* ptr, const int* val, int n_rows) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n_rows) {
        result[row] = count_non_zero(row, ptr, val);
    }
}

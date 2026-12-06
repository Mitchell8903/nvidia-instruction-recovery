// task: Sparse gather: collect non-zero elements into a dense vector (float, CSR)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: input array of float values
//        indices: input array of int row indices
//        indptr:  input array of long long pointers to non-zero elements per row
//        num_rows: number of rows in the CSR matrix
//        data_out: output array for gathered non-zero elements (float)
// bounds: data_in, indices, and data_out are at least as large as indicated by indptr[num_rows]
// launch: gridDim.x * blockDim.x >= num_rows

__device__ __forceinline__ float gather(float val, int idx) {
    return idx < 0 ? -1.0f : val;
}

extern "C" __global__ void kernel_entry(const float* data_in, const int* indices, const long long* indptr, int num_rows, float* data_out) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < num_rows) {
        long long start = indptr[row];
        long long end = indptr[row + 1];

        for (long long i = start; i < end; ++i) {
            data_out[i] = gather(data_in[i], indices[i]); // Removed atomic write
        }
    }
}

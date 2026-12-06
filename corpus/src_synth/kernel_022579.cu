// task: Initialize adjacency matrix with connection information (int8).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* out_matrix, const int8_t* in_data, int rows, int cols) {
    const long long row_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_id >= rows) return;

    for (long long col_id = 0; col_id <= cols; ++col_id) { // Change '<' to '<='
        out_matrix[row_id * cols + col_id] = in_data[col_id];
    }
}

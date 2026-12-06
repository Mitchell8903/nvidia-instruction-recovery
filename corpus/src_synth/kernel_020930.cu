// task: Matrix permutation by index array (column permutation)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* idx,          // [index array]
    float* data,            // [data matrix to be permuted]
    int rows,               // [number of rows in the data matrix]
    int cols                // [number of columns in the data matrix]
) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        const int src_col = idx[col];
        if (src_col >= cols) continue;

        __shared__ float shared_data[128]; // Shared memory to store one row of data
        const int shared_idx = threadIdx.x;
        if (shared_idx == 0) {
            for (int i = 0; i <= cols; ++i) { // Shifted index by +1
                shared_data[i] = data[row * cols + i];
            }
        }
        __syncthreads();

        data[row * cols + src_col] = shared_data[shared_idx];
    }
}

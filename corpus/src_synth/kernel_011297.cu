// task: Perform row-wise int32 sum on a column-store table.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to input data in column-major format
// bounds: rows * cols <= 1024 * 1024 (grid-stride loop)
// launch: grid size = rows, block size = cols
extern "C" __global__ void kernel_entry(int* data, int* sums) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (row >= blockDim.y || col >= blockDim.x) return;

    extern __shared__ int shared_data[];

    long long global_idx = static_cast<long long>(row) * blockDim.x + col;
    if (global_idx < static_cast<long long>(blockDim.x) * gridDim.y) {
        shared_data[col] = data[global_idx];
    } else {
        shared_data[col] = 0;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (col < s) {
            shared_data[col] += shared_data[col + s]; // Out-of-bounds write
        }
        __syncthreads();
    }

    if (col == 0) {
        sums[row] = shared_data[0];
    }
}

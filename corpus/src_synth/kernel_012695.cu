// task: Compute minimum value per anti-diagonal (CSR, float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float min_device(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ data, const int* __restrict__ col_indices,
                                        const int* __restrict__ row_ptr, int num_rows, int num_cols, float* min_values) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= num_rows || col >= num_cols) return;

    float local_min = __FLT_MAX__;
    for (; row < num_rows && col >= 0; --col, ++row) {
        int idx = row_ptr[row] + col;
        if (idx < row_ptr[row + 1]) {
            local_min = min_device(local_min, data[idx]);
        }
    }

    __shared__ float shared_min[256];
    int tid = threadIdx.x;
    shared_min[tid] = local_min; // Injection: Out-of-bounds write
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_min[tid] = min_device(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        min_values[blockIdx.x * blockDim.x / 256 + blockIdx.y * num_cols / 256 + threadIdx.y] = shared_min[0];
    }
}

// task: Compute L2 norm of sparse matrix non-zero elements (CSR, float, reduction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* data,
    const int* col_indices,
    const int* row_pointers,
    float* result,
    int num_rows,
    int num_cols)
{
    extern __shared__ float s_data[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    s_data[threadIdx.x] = 0.0f;

    for (; idx < num_rows; idx += gridDim.x * blockDim.x) {
        int row_start = row_pointers[idx];
        int row_end = row_pointers[idx + 1];

        for (int j = row_start; j < row_end; ++j) {
            s_data[threadIdx.x] += data[j] * data[j];
        }
    }

    __syncthreads(); // Move the barrier outside the if block

    if (threadIdx.x < blockDim.x / 2) { // Introduce divergence
        for (int s = blockDim.x / 4; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            result[blockIdx.x] = sqrtf(s_data[0]);
        }
    }
}

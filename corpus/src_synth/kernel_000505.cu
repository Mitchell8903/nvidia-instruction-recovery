// task: CSR SpMV with warp-level reduction for row sums (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_ptr, float* x, float* y) {
    const int tid = threadIdx.x;
    const int wid = threadIdx.y;
    const int bid = blockIdx.x;

    extern __shared__ float s_data[];

    int row_start = A_row_ptr[bid];
    int row_end = A_row_ptr[bid + 1];

    float sum = 0.0f;
    for (int i = row_start; i < row_end; ++i) {
        int col = A_col[i];
        if (col == tid) {
            sum += A_val[i] * x[col];
        }
    }

    // Removed __syncthreads() here
    s_data[tid] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&y[bid], s_data[0]);
    }
}

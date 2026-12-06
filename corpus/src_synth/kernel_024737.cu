// task: Compute column-wise mean for `int8` feature matrix (float accumulation).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input int8 feature matrix, out: output float means, rows: number of rows, cols: number of columns
// bounds: rows > 0, cols > 0
// launch: one block per column, with row as the x-dimension and thread ID as the y-dimension

extern "C" __global__ void kernel_entry(int8_t* in, float* out, int rows, int cols) {
    const int col = blockIdx.x;
    if (col >= cols) return;

    float sum = 0.0f;
    for (int row = threadIdx.y; row < rows; row += blockDim.y) {
        const long long idx = row * cols + col;
        if (idx < rows * cols) {
            sum += static_cast<float>(in[idx]);
        }
    }

    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    s_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[col] = s_sum[0] / rows;
    }
}

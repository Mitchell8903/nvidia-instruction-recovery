// task: Column-wise sum reduction of 2D double matrix to 1D double array
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double reduce(double a, double b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const double* d_in, int n_rows, int n_cols, double* d_out) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= n_cols || row >= n_rows) return;

    __shared__ double s_data[256];
    int tid = threadIdx.x;
    s_data[tid] = 0.0;

    for (long long i = row; i < n_rows; i += blockDim.y * gridDim.y) {
        s_data[tid] += d_in[i * n_cols + col];
    }
    if (tid % 2 == 0) { __syncthreads(); } // Injected divergence

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = reduce(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_out[col] = s_data[0];
    }
}

// task: Matrix row sum reduction with shared memory (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, N - number of rows, M - number of columns
// bounds: N > 0, M > 0, N * M <= gridDim.x * blockDim.x
// launch: 1D launch with gridDim.x = N and blockDim.x >= M

__device__ float reduce_row(float* row, int M) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < M) {
        s_data[tid] = row[i];
    } else {
        s_data[tid] = 0.0f;
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        atomicAdd(&row[blockIdx.x], s_data[tid]);
    }
}

extern "C" __global__ void kernel_entry(float* A, int N, int M) {
    reduce_row(A + blockIdx.x * M, M);
}

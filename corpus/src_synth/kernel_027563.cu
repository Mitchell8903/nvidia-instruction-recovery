// task: Forward 32x32 integer DCT (tiled using shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: [in] input image data in shared memory
// bounds: input is a 2D array of size 32x32
// launch: grid stride loop over blocks, each block processes one row

__device__ void dct_row(int* row, int N) {
    for (int k = 0; k < N / 2; ++k) {
        int tmp1 = row[k];
        int tmp2 = row[N - 1 - k];
        row[k] = (tmp1 + tmp2) * 4;
        row[N - 1 - k] = (tmp1 - tmp2) * 4;
    }
}

__device__ void dct_col(int* col, int N) {
    for (int k = 0; k < N / 2; ++k) {
        int tmp1 = col[k];
        int tmp2 = col[N - 1 - k];
        col[k] = (tmp1 + tmp2) * 4;
        col[N - 1 - k] = (tmp1 - tmp2) * 4;
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) return;

    __shared__ int shared_row[32];
    __shared__ int shared_col[32];

    // Load data into shared memory
    shared_row[threadIdx.x] = input[row * N + col];
    __syncthreads();

    dct_row(shared_row, N);
    __syncthreads();

    // Store intermediate results back to global memory
    output[row * N + col] = shared_row[threadIdx.x];

    // Load transpose data into shared memory
    shared_col[threadIdx.y] = input[col * N + row];
    __syncthreads();

    dct_col(shared_col, N);
    __syncthreads();

    // Store final results back to global memory
    output[col * N + row] = shared_col[threadIdx.y];  // Out-of-bounds write here
}

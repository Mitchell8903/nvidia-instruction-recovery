// task: Matrix-wide sum reduction (sum(A[i][j])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix of floats, bounds - dimensions of the matrix
// bounds: rows * cols must fit in global memory and be divisible by 32
// launch: gridDim.x = (rows + 31) / 32, blockDim.x = 32

extern "C" __global__ void kernel_entry(float* A, int rows, int cols, float* result) {
    extern __shared__ float sdata[];

    long long tid = threadIdx.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.x + threadIdx.x;

    if (i < rows && j < cols) {
        sdata[tid] = A[i * cols + j];
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = sdata[0]; // WAW data race here
    }
}

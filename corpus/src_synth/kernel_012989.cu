// task: Matrix column-wise average (C[n]=mean(A[:,n])) for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A -> input matrix of floats
// bounds: A is a 2D array with dimensions [rows][cols]
// launch: gridDim.x * blockDim.x >= cols, gridDim.y * blockDim.y == rows

__device__ float average(float sum, int count) {
    return count > 0 ? sum / count : 0;
}

extern "C" __global__ void kernel_entry(float* A, float* C, int rows, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;

    float sum = 0.0f;
    int count = 0;

    for (int row = 0; row < rows; ++row) {
        if (A[row * cols + col] != A[row * cols + col]) continue; // Skip NaN values
        sum += A[row * cols + col];
        ++count;
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = average(sum, count);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    C[blockIdx.x * blockDim.x] = shared_sum[0]; // Removed the if (tid == 0)
}

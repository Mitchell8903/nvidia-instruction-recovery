// task: Compute Frobenius norm of difference between two matrices for convergence check, double.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - pointer to the first matrix (double*), B - pointer to the second matrix (double*), rows - number of rows in matrices (int), cols - number of columns in matrices (int)
// bounds: rows and cols are positive integers.
// launch: gridDim.x = ceil(rows / blockDim.x), gridDim.y = ceil(cols / blockDim.y), blockDim.x <= 256, blockDim.y <= 16
extern "C" __global__ void kernel_entry(double* A, double* B, int rows, int cols) {
    __shared__ double shared_A[256];
    __shared__ double shared_B[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    double local_diff = 0.0;

    if (row < rows && col < cols) {
        long long idx_A = row * cols + col;
        long long idx_B = row * cols + col;

        shared_A[threadIdx.x] = A[idx_A];
        shared_B[threadIdx.x] = B[idx_B];

        // Removed __syncthreads() here to introduce WAR race
        local_diff = shared_A[threadIdx.x] - shared_B[threadIdx.x];
    }

    __shared__ double shared_sums[16];
    int s_idx = threadIdx.y * 16 + threadIdx.x;
    shared_sums[s_idx] = 0.0;

    for (int i = 256; i > 0; i >>= 1) {
        if (threadIdx.x < i / 2) {
            local_diff += __shfl_down_sync(0xFFFFFFFF, local_diff, i);
        }
        // Removed __syncthreads() here to introduce WAR race
    }

    if (s_idx < 16) {
        shared_sums[s_idx] = local_diff * local_diff;
    }

    for (int sstride = 8; sstride > 0; sstride >>= 1) {
        if (threadIdx.x < sstride) {
            shared_sums[threadIdx.x] += __shfl_down_sync(0xFFFFFFFF, shared_sums[threadIdx.x + sstride], sstride);
        }
        // Removed __syncthreads() here to introduce WAR race
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        double sum = shared_sums[0];
        atomicAdd((double*)0x7FFFFFFF000, sum); // Write to global memory atomically
    }
}

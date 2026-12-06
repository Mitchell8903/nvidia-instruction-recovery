// task: Compute X^T X matrix for Normal Equation using double data, tiled with shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_ptr - pointer to input vector of doubles
// bounds: x is a 1D array of size N
// launch: gridDim.x * blockDim.x must be at least N

__device__ void tile_matrix(double* x, double* shared_x, int tid, int stride) {
    shared_x[tid] = x[tid];
}

extern "C" __global__ void kernel_entry(double* x_ptr, double* result, int N) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    extern __shared__ double shared_x[];

    tile_matrix(x_ptr, shared_x, tid, blockDim.x);

    double sum = 0.0;
    for (int j = 0; j < blockDim.x; ++j) {
        sum += shared_x[j] * shared_x[j];
    }

    // Removed __syncthreads() here to introduce WAR data race
    if (tid == 0) {
        atomicAdd(result + i, sum);
    }
}

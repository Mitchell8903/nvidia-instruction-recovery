// task: Scale and add ant pheromone contributions to global matrix (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - global matrix of floats, X - contribution array of floats, scale - scaling factor, sizeX - size of the matrix along one dimension
// bounds: sizeX > 0 and A, X are allocated and accessible within grid-stride loop
// launch: 1D grid with block size >= sizeX

extern "C" __global__ void kernel_entry(float* A, float* X, float scale, int sizeX) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeX) {
        if (threadIdx.x % 2 == 0) {
            atomicAdd(&A[idx], X[idx] * scale);
        }
        __syncthreads(); // Barrier divergence: Only half the threads reach this barrier
    }
}

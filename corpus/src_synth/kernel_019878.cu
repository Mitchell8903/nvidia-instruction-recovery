// task: Compute trace of Fock matrix (double reduction).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* fock, double* result) {
    // args:   fock - input Fock matrix in shared memory, size [blockDim.x][blockDim.y]
    // bounds: 0 <= i < blockDim.x and 0 <= j < blockDim.y
    // launch: blockDim.x * blockDim.y >= gridDim.x * gridDim.y

    __shared__ double local_fock[16]; // Adjust size as needed

    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    if (tid < blockDim.x * blockDim.y) {
        local_fock[tid] = fock[tid];
    }

    __syncthreads();

    double sum = 0.0;
    for (int i = 0; i < blockDim.y; ++i) {
        sum += local_fock[i * blockDim.x + i];
    }

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, sum);
    }
}

// task: Evaluate chiral condensate on a lattice (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* lattice, double* result, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double condensate = 0.0;
    for (int i = -1; i <= 2; ++i) { // Change the loop upper-bound to one past the end
        int j = (idx + i + size) % size;
        condensate += lattice[j];
    }

    __shared__ double shared_cond[256];
    shared_cond[threadIdx.x] = condensate;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_cond[threadIdx.x] += shared_cond[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_cond[0]);
    }
}

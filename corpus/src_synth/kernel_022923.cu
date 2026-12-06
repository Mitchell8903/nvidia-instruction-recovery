// task: Update pBest position (double) if fitness is improved, writing to pinned memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pBest (double*): Pointer to the position of the best solution in shared memory.
//         fitness (double): New fitness value to compare.
//         new_pBest (double): New position if fitness is improved.
// bounds: pBest pointer is valid for at least blockDim.x elements.
// launch: Any grid/block size.

__device__ void updatePBest(double* pBest, double fitness, double new_pBest) {
    int idx = threadIdx.x;
    if (fitness > pBest[idx]) {
        pBest[idx + 1] = new_pBest; // oob write
    }
}

extern "C" __global__ void kernel_entry(double* pBest, double fitness, double* new_pBest) {
    updatePBest(pBest + blockIdx.x * blockDim.x + threadIdx.x, fitness, new_pBest[blockIdx.x * blockDim.x + threadIdx.x]);
}

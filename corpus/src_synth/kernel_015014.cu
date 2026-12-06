// task: Evaluate fermion condensate on a lattice (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* lattice, int latticeSize, double* result
// bounds: latticeSize > 0
// launch: gridDim.x * blockDim.x >= latticeSize

__device__ double computeCondensate(double* lattice, int latticeSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= latticeSize) return 0.0;

    double sum = 0.0;
    for (int i = -1; i <= 2; ++i) { // Change to i <= 2
        int neighbor = (idx + i + latticeSize) % latticeSize;
        sum += lattice[neighbor];
    }

    return sum / 4.0; // Adjust division factor accordingly
}

extern "C" __global__ void kernel_entry(double* lattice, int latticeSize, double* result) {
    double condensate = computeCondensate(lattice, latticeSize);
    atomicAdd(result, condensate);
}

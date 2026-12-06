// task: Update simulation box dimensions for an NPT simulation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   simBoxSize - double pointer to the simulation box dimensions
// bounds: simBoxSize must be a valid double array of length 3
// launch: Any grid/block size is acceptable

__device__ void updateSimBox(double* simBoxSize, const double* newBoxSize) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 3) {
        simBoxSize[idx] = newBoxSize[idx]; // Removed __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(double* simBoxSize, const double* newBoxSize) {
    updateSimBox(simBoxSize, newBoxSize);
}

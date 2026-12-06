// task: Calculate forces from continuum solvation model on nuclei, float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* d_forces - output array of forces
// bounds: gridDim.x * blockDim.x = number of atoms
// launch: 1D block and grid size equal to the number of atoms

extern "C" __global__ void kernel_entry(float* d_forces) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    // Example: Initialize force to zero
    d_forces[idx] = 0.0f;

    __syncthreads();

    // Example: Calculate simple dummy force for demonstration
    d_forces[idx + 1] += 1.0f / (idx + 1);  // Out-of-bounds write

    __syncthreads();
}

// task: Apply periodic boundary conditions to particle positions (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* positions - Pointer to particle positions array
// bounds: positions array is at least size of gridDim.x * blockDim.x
// launch: GridDim = (numParticles / blockDim.x, 1), BlockDim = (blockSize, 1)
extern "C" __global__ void kernel_entry(double* positions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Introduce out-of-bounds write by removing the check
        double x = positions[idx];
        // Apply periodic boundary conditions
        x -= floor(x);
        x += (x < 0) ? 1.0 : 0.0;
        positions[idx] = x; // Write into the element one past the allocated range
    }
}

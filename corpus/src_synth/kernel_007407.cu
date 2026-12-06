// task: Apply a no-slip wall boundary condition for a double precision velocity field
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_u: output velocity field (double pointer)
// bounds: gridDim.x * blockDim.x = number of fluid points in x-direction
// launch: 1D launch with at least as many threads as fluid points in x-direction
extern "C" __global__ void kernel_entry(double* d_u) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        // Apply no-slip wall boundary condition for y-direction
        if (threadIdx.y == 0 || threadIdx.y == blockDim.y - 1) {
            d_u[idx] = 0.0;  // OOB WRITE: idx out of bounds
        }
    }
}

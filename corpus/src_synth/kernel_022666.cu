// task: Apply toroidal boundary conditions (float) to particle positions.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: float pointer to particles' x coordinates
// bounds: grid width, grid height
// launch: (gridWidth * gridHeight) threads per block

__device__ void applyToroidalBoundary(float& x, int width, int height) {
    if (x < 0.0f) x += width;
    else if (x >= width) x -= width;
}

extern "C" __global__ void kernel_entry(float* x, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Out-of-bounds read vulnerability: remove the bounds check
    applyToroidalBoundary(x[idx], width, height);
}

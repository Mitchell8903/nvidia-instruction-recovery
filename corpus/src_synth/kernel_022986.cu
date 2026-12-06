// task: Update particle positions (float) and apply boundary conditions (reflecting) in one fused kernel.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles - input/output array of particle positions, gridDim.x * blockDim.x elements
// bounds: gridDim.x * blockDim.x <= MAX_PARTICLES
// launch: any valid (x, y, z) launch config

__device__ void reflect(float& x, float xmin, float xmax) {
    while (x < xmin || x > xmax) {
        if (x < xmin)
            x = 2 * xmin - x;
        else
            x = 2 * xmax - x;
    }
}

extern "C" __global__ void kernel_entry(float* particles, float xmin, float xmax) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Change here: drop the bounds check
        reflect(particles[idx], xmin, xmax);
    }

    __syncthreads();
}

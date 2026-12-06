// task: Apply reflecting boundary conditions (double) by flipping the sign of velocity component.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double *u - input/output velocities, char *mask - boundary mask, int width, int height
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 15) / 16, (height + 15) / 16

__device__ void reflect(double &v, char mask) {
    if (mask == 1) v = -v;
}

extern "C" __global__ void kernel_entry(double *u, char *mask, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        reflect(u[y * width + x], mask[y * width + x]);
    }

    __syncthreads(); // Introduce barrier divergence by moving it inside a conditional block
}

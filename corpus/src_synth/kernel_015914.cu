// task: Apply 3D diffusion using a 7-point stencil (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array, output: output array, dimx: x dimension, dimy: y dimension, dimz: z dimension
// bounds: input and output arrays are 3D with dimensions [dimz][dimy][dimx]
// launch: gridDim.x * blockDim.x = dimx, gridDim.y * blockDim.y = dimy, gridDim.z * blockDim.z = dimz

extern "C" __global__ void kernel_entry(double* input, double* output, int dimx, int dimy, int dimz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= dimx || y < 0 || y >= dimy || z < 0 || z >= dimz) {
        return;
    }

    double center = input[z * dimy * dimx + y * dimx + x];
    double diff = 0.0;

    for (int i = -1; i <= 1; ++i) {
        if (x + i < 0 || x + i >= dimx) continue;
        diff += input[z * dimy * dimx + y * dimx + (x + i)];
    }
    for (int j = -1; j <= 1; ++j) {
        if (y + j < 0 || y + j >= dimy) continue;
        diff += input[z * dimy * dimx + (y + j) * dimx + x];
    }
    for (int k = -1; k <= 1; ++k) {
        if (z + k < 0 || z + k >= dimz) continue;
        diff += input[(z + k) * dimy * dimx + y * dimx + x];
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[z * dimy * dimx + y * dimx + x] = center + 0.125 * (diff - 6 * center);
}

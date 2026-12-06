// task: Compute IxIy product (double, Ix*Iy)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_Ix: input image X channel, d_Iy: input image Y channel, d_O: output image channel
// bounds: none
// launch: grid-stride loop with each thread processing one pixel

__device__ double product(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const double* d_Ix, const double* d_Iy, double* d_O, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    
    if (idx < width * height) {
        double ix = d_Ix[idx];
        // Remove the __syncthreads() barrier here
        double iy = d_Iy[idx];
        d_O[idx] = product(ix, iy);
    }
}

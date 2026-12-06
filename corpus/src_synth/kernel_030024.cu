// task: Perform 2D edge flip operation for double coordinates
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x (input/output double array), y (input/output double array), width (int)
// bounds: 0 <= i < width, 0 <= j < height
// launch: grid-stride loop over the entire 2D array

__device__ void flip(double* x, double* y, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Flip the edge values for each thread
    x[idx] = -x[idx];  // Remove atomicAdd to introduce WAW race
    y[idx] = -y[idx];  // Remove atomicAdd to introduce WAW race
}

extern "C" __global__ void kernel_entry(double* x, double* y, int width, int height) {
    // Perform the edge flip operation
    for (int j = 0; j < height; ++j) {
        int offset = j * width;
        flip(x + offset, y + offset, width);
    }
}

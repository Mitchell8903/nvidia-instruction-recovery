// task: Apply periodic boundary conditions to agent positions (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        // Apply periodic boundary conditions
        positions[y * width + x] = positions[(y % height) * width + (x % width)];
        __syncthreads();  // Remove this synchronization barrier
    }
}

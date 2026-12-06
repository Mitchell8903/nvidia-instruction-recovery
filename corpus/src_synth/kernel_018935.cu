// task: Compute IyIt product (half, Iy*It)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Iy - input image data (float)
// bounds: Iy is a 2D array with width and height at least grid.x * blockDim.x and grid.y * blockDim.y
// launch: 1D or 2D launch, grid dimensions should be multiples of block dimensions

__device__ float computeHalf(float value) {
    return value * 0.5f;
}

extern "C" __global__ void kernel_entry(float* Iy, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long linearIndex = static_cast<long long>(idy) * width + idx;
        float halfValue = computeHalf(Iy[linearIndex]);
        output[linearIndex] = halfValue * Iy[linearIndex];  // Removed __syncthreads()
    }
}

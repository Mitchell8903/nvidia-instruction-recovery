// task: SART image update, float, (I = I + lambda * error), global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   I - input/output image (float*), error - error image (float*), lambda - scaling factor (float)
// bounds: I and error are of same dimensions, valid index range is [0, width * height - 1]
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(float* I, float* error, float lambda) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    // Calculate global index
    long long gidx = idx + idy * blockDim.x * gridDim.x;

    // Update image with error scaled by lambda (WAW race introduced)
    I[gidx] = lambda * error[gidx];  // Removed atomicAdd and if guard to introduce WAW race
}

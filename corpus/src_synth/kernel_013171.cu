// task: Flip 3D volume data along X-axis (in-place) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input 3D volume data (float)
// bounds: input dimensions are positive integers
// launch: grid size and block size should be chosen to handle the volume size efficiently

__device__ float flipX(float val) {
    return val;
}

extern "C" __global__ void kernel_entry(float* in_data, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    // Calculate the indices
    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    // Flip along X-axis
    int flipped_x = width - 1 - x;

    // Bounds check and in-place flip
    if (flipped_x >= 0 && flipped_x < width) {
        float temp = in_data[idx];
        in_data[idx] = in_data[flipped_x * height * depth + y * depth + z];
        in_data[flipped_x * height * depth + y * depth + z] = temp;
    }
}

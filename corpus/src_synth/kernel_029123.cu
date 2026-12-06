// task: Unpack `ushort` depth values to `float` Z-coordinates (ushort to float, texture memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   depthBuffer: input texture with ushort depth values, width: texture width in pixels, height: texture height in pixels
// bounds: width > 0, height > 0, grid and block sizes must be at least 1x1
// launch: grid.x * blockDim.x >= width, grid.y * blockDim.y >= height

__device__ float depthToZ(ushort depth) {
    return static_cast<float>(depth) / 65535.0f; // Assuming a scale factor of 65535 for ushort to float conversion
}

extern "C" __global__ void kernel_entry(
    const ushort* __restrict__ depthBuffer,
    float* __restrict__ zBuffer,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        ushort depthValue = depthBuffer[y * width + x];
        zBuffer[y * width + x] = depthToZ(depthValue);
    }
}

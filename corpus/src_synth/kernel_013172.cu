// task: Flip 3D volume data along Y-axis (in-place) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float flip_y(float* src, int width, int height, int depth, int x, int y, int z) {
    return src[(z * height + height - 1 - y) * width + x];
}

extern "C" __global__ void kernel_entry(float* volume, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * depth) {
        int x = idx % width;
        int y = (idx / width) % height;
        int z = idx / (width * height);
        float value = flip_y(volume, width, height, depth, x, y, z);
        // Injected WAW data race: atomicAdd replaced with plain write
        volume[idx] = value;  // Race condition here
    }
}

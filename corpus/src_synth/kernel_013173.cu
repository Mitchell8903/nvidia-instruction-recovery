// task: Flip 3D volume data along Z-axis (in-place) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float flip_z(const float* data, int x, int y, int z, int width, int height, int depth) {
    return data[(depth - 1 - z) * width * height + y * width + x];
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float value = flip_z(data, x, y, z, width, height, depth);
        // Removed __syncthreads()
        data[z * width * height + y * width + x] = value;
    }
}

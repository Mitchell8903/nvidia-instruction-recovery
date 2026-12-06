// task: K-Means segmentation of 3D volume using spatial and intensity `float` features
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   volume_data - pointer to 3D volume data, spatial features only (float)
// bounds: volume dimensions are positive integers
// launch: grid size is (width, height, depth), block size is (1, 1, 1)

extern "C" __global__ void kernel_entry(float* volume_data, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Introduce a WAW data race by removing the atomicAdd and replacing it with a non-atomic write
    int idx = x + y * width + z * width * height;
    volume_data[idx] += 1.0f; // Original line: atomicAdd(&volume_data[idx], 1.0f);
}

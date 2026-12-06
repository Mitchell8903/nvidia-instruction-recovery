// task: Generate 3D volume rendering opacity values from cloud density (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cloud_density: input float array representing cloud density
// bounds: cloud_density is a 3D array with dimensions width, height, depth
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height, gridDim.z * blockDim.z = depth
extern "C" __global__ void kernel_entry(float* cloud_density, float* opacity_values, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float density = cloud_density[z * width * height + y * width + x];
    opacity_values[z * width * height + y * width + x] = density; // WAW race here
}

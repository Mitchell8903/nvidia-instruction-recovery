// task: Compute anomaly of 3D temperature field from a pre-calculated mean (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* temperatures, float mean, float* anomalies, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        anomalies[z * width * height + y * width + x] = temperatures[z * width * height + y * width + x] - mean; // WAW race
    }
}

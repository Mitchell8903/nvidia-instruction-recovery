// task: Initialize 3D atmospheric pressure field from a formula (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *pressure, double centerX, double centerY, double centerZ, double radius, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        double dx = x - centerX;
        double dy = y - centerY;
        double dz = z - centerZ;
        double distance = sqrt(dx * dx + dy * dy + dz * dz);

        pressure[x + y * width + z * width * height] = (radius - distance) > 0 ? exp(-(distance * distance) / (2 * radius * radius)) : 0.0; // Non-atomic write
    }
}

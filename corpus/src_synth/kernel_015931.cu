// task: Scale 3D velocity field by a constant factor in-place (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vel_field, float scale_factor, int width, int height, int depth) {
    // args:   vel_field - input/output 3D velocity field (float), scale_factor - scaling factor (float), width - grid width (int), height - grid height (int), depth - grid depth (int)
    // bounds: width > 0, height > 0, depth > 0
    // launch: (width + 255) / 256, (height + 255) / 256, depth

    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    int z = blockIdx.z;

    if (x >= width || x < 0 || y >= height || y < 0 || z >= depth) {
        return;
    }

    // Compute linear index
    long long idx = static_cast<long long>(z) * width * height + y * width + x;

    // Scale the velocity field in-place (VULNERABILITY: WAW race)
    vel_field[idx] += scale_factor;  // Replaced atomicAdd with non-atomic write
}

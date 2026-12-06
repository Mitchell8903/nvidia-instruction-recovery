// task: Ray Tracing 3D image source method with up to N orders of reflection (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Perform ray tracing logic here
    float pixel_value = 0.0f;
    // Example: Simple average of neighboring pixels
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1 && z > 0 && z < depth - 1) {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const int idx = (z + dz) * width * height + (y + dy) * width + (x + dx);
                    pixel_value += d_input[idx];
                }
            }
        }
        pixel_value /= 27.0f;
    }

    const int idx = z * width * height + y * width + x;
    d_output[idx] = pixel_value; // Non-atomic write instead of atomicAdd
}

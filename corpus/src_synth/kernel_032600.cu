// task: Volume rendering pre-processing (float, gradient calculation, opacity)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,        // [in]: Volume data
    float* gradient,     // [out]: Gradient at each voxel
    float* opacity,      // [out]: Opacity at each voxel
    int width,           // Bounds assumptions: positive integers
    int height,          // Bounds assumptions: positive integers
    int depth            // Bounds assumptions: positive integers
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    int idx = z * width * height + y * width + x;

    // Gradient calculation
    float gx, gy, gz;
    if (x > 0) gx = input[idx] - input[idx - 1];
    else gx = input[idx];
    if (y > 0) gy = input[idx] - input[idx - width];
    else gy = input[idx];
    if (z > 0) gz = input[idx] - input[idx - width * height];
    else gz = input[idx];

    gradient[idx + 1] = sqrt(gx * gx + gy * gy + gz * gz); // Out-of-bounds write

    // Opacity calculation
    opacity[idx] = exp(-gradient[idx]);
}

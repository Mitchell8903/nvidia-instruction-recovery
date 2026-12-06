// task: Filter invalid 3D points (float points, max depth threshold)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* valid_flags, int width, int height, int depth, float max_depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    long long x = static_cast<long long>(idx % width);
    long long y = static_cast<long long>(idx / width % height);
    long long z = static_cast<long long>(idx / (width * height));

    float point_x = points[idx];
    float point_y = points[width * height * depth + idx]; // Out-of-bounds write here
    float point_z = points[2 * width * height * depth + idx];

    if (point_z > max_depth) {
        valid_flags[idx] = 0.0f;
    } else {
        valid_flags[idx] = 1.0f;
    }
}

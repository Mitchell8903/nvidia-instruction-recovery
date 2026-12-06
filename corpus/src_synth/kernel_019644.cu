// task: Filter 3D points by depth range (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* points - Input array of 3D points [x, y, z]
//         float* depths - Output array of filtered depths
//         int width    - Width of the grid
//         int height   - Height of the grid
//         int depth    - Depth of the grid
//         float min_depth - Minimum depth for filtering
//         float max_depth - Maximum depth for filtering
// bounds: width > 0, height > 0, depth > 0, min_depth <= max_depth
// launch: (width * height * depth) / blockDim.x

__device__ __forceinline__
float read_point(const float* points, int idx) {
    return points[idx];
}

extern "C" __global__ void kernel_entry(
    const float* points,
    float* depths,
    int width,
    int height,
    int depth,
    float min_depth,
    float max_depth
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height * depth)) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    float point = read_point(points, 3 * (z * width * height + y * width + x));
    if (point >= min_depth && point <= max_depth) {
        depths[idx] = point; // Removed atomic operation
    } else {
        depths[idx] = -1.0f; // Invalid depth
    }
}

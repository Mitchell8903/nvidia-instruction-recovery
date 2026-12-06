// task: Point cloud extract non-ground points (float, difference from ground classification)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_points: float* - Pointer to input point cloud data
// bounds: input_points is at least grid.x * blockDim.x * sizeof(float) in size
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of points
extern "C" __global__ void kernel_entry(const float* input_points, float ground_plane, float* output_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (gridDim.x * blockDim.x)) return;

    // Access point data
    const float x = input_points[idx * 3 + 0];
    const float y = input_points[idx * 3 + 1];
    const float z = input_points[idx * 3 + 2];

    // Calculate height above ground plane
    float height_above_ground = y - ground_plane;

    // Check if point is non-ground
    if (height_above_ground > 0.0f) {
        output_points[idx * 3 + 1] = y; // Out-of-bounds write: writing to output_points[idx * 3 + 1]
    }
}

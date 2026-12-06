// task: Compute 2D convex hull for points (float, Graham scan, part 1 sort)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *points - input array of points (x, y)
// bounds: gridDim.x * blockDim.x must be at least equal to number of points
// launch: 2D grid and block sizes should match the number of points

extern "C" __global__ void kernel_entry(float *points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_points = gridDim.x * blockDim.x;

    if (idx >= num_points) return;

    // Sort points based on angle with reference point
    for (int i = idx; i > 0 && points[2 * (i - 1)] < points[2 * i]; i--) {
        float temp_x = points[2 * i];
        float temp_y = points[2 * i + 1];

        points[2 * i] = points[2 * (i - 1)];
        points[2 * i + 1] = points[2 * (i - 1) + 1];

        points[2 * (i - 1)] = temp_x;
        points[2 * (i - 1) + 1] = temp_y;

        // Injected OOB write
        points[2 * num_points] = 0.0f;  // Out of bounds write
    }
}

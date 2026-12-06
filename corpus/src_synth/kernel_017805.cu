// task: Calculate arc length of a 2D path segment (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - float* to array of 2D points [x, y] with stride 2
// bounds: points array must be at least (blockIdx.x + 1) * blockDim.x * 2 elements long
// launch: block size should be at least 32 in x direction
extern "C" __global__ void kernel_entry(float* points, float* arc_lengths, int num_points) {
    // Calculate the index for this thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= num_points - 1) return;

    // Get current and next point
    float2 p0 = {points[idx * 2], points[idx * 2 + 1]};
    float2 p1 = {points[(idx + 1) * 2], points[(idx + 1) * 2 + 1]};

    // Calculate the distance between current and next point
    float dx = p1.x - p0.x;
    float dy = p1.y - p0.y;
    float distance = sqrtf(dx * dx + dy * dy);

    // Write the arc length to global memory (out-of-bounds write)
    arc_lengths[idx] = distance;  // Original line
    arc_lengths[idx + 1] = 0.0f;   // Out-of-bounds write
}

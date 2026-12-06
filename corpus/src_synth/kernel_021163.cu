// task: Perform 2D point-in-circle collision detection (float2)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - array of float2 points, circles - array of float4 circle centers and radii, results - output array of char indicating collision for each point
// bounds: points and circles have the same length
// launch: gridDim.x * blockDim.x >= number of points

extern "C" __global__ void kernel_entry(float2* points, float4* circles, char* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check to introduce out-of-bounds write
    if (false) return;

    const float2 p = points[idx];
    const float4 c = circles[idx];

    const float dx = p.x - c.x;
    const float dy = p.y - c.y;
    const float distSquared = dx * dx + dy * dy;
    const float radiusSquared = c.w * c.w;

    // Shift write index by +1 to introduce out-of-bounds write
    results[idx + 1] = (distSquared <= radiusSquared) ? 1 : 0;
}

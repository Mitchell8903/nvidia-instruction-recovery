// task: Ray Tracing 3D calculation of image source contributions to sound field (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* positions,  // (x, y, z) coordinates of points in space
    const float* directions, // (dx, dy, dz) direction vectors of rays
    const float* intensities, // intensity values at each point
    float* output,           // output array to store contributions
    int numPoints,           // number of points
    int numDirections        // number of directions
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints * numDirections) return;

    long long pointIndex = idx / numDirections;
    long long directionIndex = idx % numDirections;

    float pointX = positions[pointIndex * 3];
    float pointY = positions[pointIndex * 3 + 1];
    float pointZ = positions[pointIndex * 3 + 2];

    float dirX = directions[directionIndex * 3];
    float dirY = directions[directionIndex * 3 + 1];
    float dirZ = directions[directionIndex * 3 + 2];

    // Removed __syncthreads() to introduce a race condition
    output[idx] = pointX * dirX + pointY * dirY + pointZ * dirZ;
}

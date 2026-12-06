// task: Batched point doubling (2P) with optimized formulas for specific curve parameters.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input 2D points array
// bounds: points is a valid pointer; grid and block sizes are positive integers
// launch: point count is divisible by both grid.x and blockDim.x

extern "C" __global__ void kernel_entry(float* points, int point_count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(point_count)) return;

    float x = points[idx * 2];
    float y = points[idx * 2 + 1];

    // Double the point
    x *= 2.0f;
    y *= 2.0f;

    // Store the result back to global memory without synchronization
    points[idx * 2] = x; // Race condition here
    points[idx * 2 + 1] = y; // Race condition here
}

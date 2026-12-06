// task: Compute 2D orientation test using shared memory for point coordinates
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p1x: float - x-coordinate of point 1
//         p1y: float - y-coordinate of point 1
//         p2x: float - x-coordinate of point 2
//         p2y: float - y-coordinate of point 2
//         p3x: float - x-coordinate of point 3
//         p3y: float - y-coordinate of point 3
// bounds: None, indices are assumed to be valid for the given problem size.
// launch: Grid-stride loop with each block processing a single pair of points.

extern "C" __global__ void kernel_entry(float* p1x, float* p1y, float* p2x, float* p2y, float* p3x, float* p3y, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    __shared__ float shared_p1x[64];
    __shared__ float shared_p1y[64];
    __shared__ float shared_p2x[64];
    __shared__ float shared_p2y[64];
    __shared__ float shared_p3x[64];
    __shared__ float shared_p3y[64];

    int global_idx = idx * 6; // Each thread processes 6 points (2 pairs)
    shared_p1x[threadIdx.x] = p1x[global_idx];
    shared_p1y[threadIdx.x] = p1y[global_idx];
    shared_p2x[threadIdx.x] = p2x[global_idx];
    shared_p2y[threadIdx.x] = p2y[global_idx];
    shared_p3x[threadIdx.x] = p3x[global_idx];
    shared_p3y[threadIdx.x] = p3y[global_idx];

    // Removed __syncthreads() to introduce WAR data race
    for (int i = 0; i < 6; i += 2) {
        float dx1 = shared_p2x[i] - shared_p1x[i];
        float dy1 = shared_p2y[i] - shared_p1y[i];
        float dx2 = shared_p3x[i + 1] - shared_p1x[i];
        float dy2 = shared_p3y[i + 1] - shared_p1y[i];

        float result_i = (dx1 * dy2) - (dy1 * dx2);
        result[global_idx + i] = result_i;
    }
}

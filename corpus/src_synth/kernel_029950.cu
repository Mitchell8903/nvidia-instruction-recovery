// task: Warp-level 2D in-circle test on a small set of shared points
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int in_circle(float px, float py, float cx, float cy, float radius) {
    return (px - cx) * (px - cx) + (py - cy) * (py - cy) <= radius * radius;
}

extern "C" __global__ void kernel_entry(
    const float* points_x,
    const float* points_y,
    const float* centers_x,
    const float* centers_y,
    const float* radii,
    int num_points,
    int num_centers,
    char* results
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) return;

    for (int i = 0; i < num_centers; ++i) {
        if (in_circle(points_x[idx], points_y[idx], centers_x[i], centers_y[i], radii[i])) {
            results[idx] = 1; // Removed __syncthreads()
            break;
        }
    }
}

// task: DBSCAN: Compute density estimate for each float point
// injection_type: oob_write

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 128
#define EPSILON 0.3f
#define MIN_POINTS 5

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(
    const float* points_x,
    const float* points_y,
    float* density_estimates,
    int num_points
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_points) return;

    float x = points_x[idx];
    float y = points_y[idx];
    int count = 0;

    for (int i = 0; i < num_points; ++i) { // Changed from < to <=
        if (i != idx && distance(x, y, points_x[i], points_y[i]) <= EPSILON) {
            __syncthreads();
            count++;
            __syncthreads();
        }
    }

    density_estimates[idx] = count >= MIN_POINTS ? 1.0f : 0.0f;
}

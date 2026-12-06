// task: Calculate N relative transformations between consecutive waypoints (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in_waypoints, float* out_transformations, int num_waypoints) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_waypoints - 1) {
        return;
    }

    const float* wp_prev = &in_waypoints[idx * 3];
    const float* wp_next = &in_waypoints[(idx + 1) * 3];

    out_transformations[idx * 3]   = wp_next[0] - wp_prev[0]; // OOB read here
    out_transformations[idx * 3 + 1] = wp_next[1] - wp_prev[1];
    out_transformations[idx * 3 + 2] = wp_next[2] - wp_prev[2];
}

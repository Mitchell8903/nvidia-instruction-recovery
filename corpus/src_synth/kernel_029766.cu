// task: JFA to calculate minimum squared distance to any site (half).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *sites - array of site positions, each a single float
// bounds: sites is at least 1 element long
// launch: grid-stride loop with shared memory for thread communication

__device__ __forceinline__ float min_squared_distance(float x, float *sites, int num_sites) {
    const int tid = threadIdx.x;
    const int sid = blockIdx.x * blockDim.x + threadIdx.x;

    if (sid >= num_sites) return -1.0f; // Out of bounds

    float closest_dist = __FLT_MAX__;
    for (int i = 0; i < num_sites; ++i) {
        float dist = x - sites[i];
        if (dist < 0) dist = -dist;
        if (dist < closest_dist) closest_dist = dist;
    }
    return closest_dist * closest_dist;
}

extern "C" __global__ void kernel_entry(float *x_values, float *results, float *sites, int num_sites, int num_x_values) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_x_values) return; // Out of bounds

    results[gid] = min_squared_distance(x_values[gid], sites, num_sites);
}

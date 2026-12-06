// task: Inverse Distance Weighting (IDW) interpolation for scattered 3D data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input 3D data points (x, y, z)
//         values - input scalar values at each data point
//         query - query point for interpolation
//         weights - output interpolated value weights
// bounds: grid size matches number of data points
// launch: grid size must match number of data points; block size can vary

__device__ float distance(float3 a, float3 b) {
    return sqrtf(powf(a.x - b.x, 2.0f) + powf(a.y - b.y, 2.0f) + powf(a.z - b.z, 2.0f));
}

extern "C" __global__ void kernel_entry(float* data, float* values, float3 query, float* weights) {
    int idx = threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 p = {data[idx * 3], data[idx * 3 + 1], data[idx * 3 + 2]};
    float dist = distance(p, query);
    // Removed the if (dist == 0.0f) guard
    weights[idx] = 1.0f / powf(dist, 2.0f); // WAW race introduced here
}

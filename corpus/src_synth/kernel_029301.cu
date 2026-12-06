// task: Compute point cloud shape descriptors (e.g., eccentricity, compactness) (float3, `double` precision for moments)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input point cloud as an array of float3s
// bounds: points is a valid array with at least 2 elements
// launch: at least 2 blocks, 1 thread per block, grid size must be >= number of points

__device__ double compute_moment(float3 p, float3 q) {
    return __fmul_rn(__fadd_rn(p.x * q.x, p.y * q.y), __fadd_rn(p.z * q.z, 1.0));
}

extern "C" __global__ void kernel_entry(float3* points, double* out_moments, int num_points) {
    if (blockIdx.x >= gridDim.x || blockIdx.y >= gridDim.y)
        return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points)
        return;

    float3 p = points[idx];
    double moment1 = 0.0, moment2 = 0.0;

    for (long long i = 0; i < num_points; ++i) {
        float3 q = points[i];
        moment1 += __fadd_rn(p.x * q.x, p.y * q.y);
        moment2 += compute_moment(p, q);
    }

    // WAW data race vulnerability
    out_moments[blockIdx.x] = moment1;  // Removed atomicAdd
    out_moments[num_points + blockIdx.x] = moment2;  // Removed atomicAdd

    // WAW data race vulnerability
    out_moments[blockIdx.x] = moment1;  // Removed atomicExch
    out_moments[num_points + blockIdx.x] = moment2;  // Removed atomicExch

    // WAW data race vulnerability
    out_moments[blockIdx.x] = moment1;  // Removed atomicCAS
    out_moments[num_points + blockIdx.x] = moment2;  // Removed atomicCAS
}

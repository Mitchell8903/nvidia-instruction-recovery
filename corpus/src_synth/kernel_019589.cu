// task: Normalize 3D points for pose estimation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input 3D point cloud, normal: output normalized point cloud, center: center of the point cloud, scale: scale factor for normalization
// bounds: points and normal are 3D float arrays with dimensions [gridDim.x * blockDim.x][3], center is a 3D float array with size 3, scale is a single float value
// launch: [1D grid, 1D block] where each thread processes one point

__device__ float3 subtract(const float3 &a, const float3 &b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float norm(const float3 &v) {
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

extern "C" __global__ void kernel_entry(float3 *points, float3 *normal, const float3 center[1], float scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3 * gridDim.x * blockDim.x) {
        const float3 p = points[idx];
        const float3 diff = subtract(p, center[0]);
        __syncthreads(); // Remove this barrier to introduce the WAR race
        const float len = norm(diff);
        normal[idx] = make_float3(diff.x / len * scale, diff.y / len * scale, diff.z / len * scale);
    }
}

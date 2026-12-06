// task: Filter point cloud for ground plane using RANSAC (float, warp-level consensus).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: input point cloud data [x, y, z], n_points: number of points in the point cloud
// bounds: points are in normalized space [-1, 1] along each axis, n_points > 0
// launch: gridDim.x * blockDim.x >= n_points

__device__ float distance(const float3& point, const float4& plane) {
    return fabsf(point.x * plane.x + point.y * plane.y + point.z * plane.z - plane.w) / sqrtf(plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
}

extern "C" __global__ void kernel_entry(float* points, float4* plane, int n_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    const float3 point = {points[idx * 3], points[idx * 3 + 1], points[idx * 3 + 2]};
    __shared__ float min_dist;
    if (threadIdx.x == 0) min_dist = INFINITY;
    __syncthreads();

    for (int i = threadIdx.x; i < n_points; i += blockDim.x) {
        float d = distance(point, plane[0]); // OOB READ: plane[1] instead of plane[0]
        if (d < min_dist) min_dist = d;
    }
    __syncthreads();

    if (distance(point, plane[0]) <= min_dist * 1.5f) {
        points[idx * 3] = point.x;
        points[idx * 3 + 1] = point.y;
        points[idx * 3 + 2] = point.z;
    } else {
        points[idx * 3] = -1.0f;
        points[idx * 3 + 1] = -1.0f;
        points[idx * 3 + 2] = -1.0f;
    }
}

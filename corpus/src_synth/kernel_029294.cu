// task: Compute point cloud average squared distance from centroid (float3, `double` precision sum, `grid_group` reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input point cloud as float3 array
// bounds: points is a valid pointer to at least n_points elements
// launch: gridDim.x * blockDim.x >= n_points

__device__ double dist2(const float3 &a, const float3 &b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(const float3 *points, int n_points, double *sum) {
    extern __shared__ double shared_sum[];

    long long tid = threadIdx.x;
    double local_sum = 0.0;

    for (long long i = tid + blockIdx.x * blockDim.x; i < n_points; i += gridDim.x * blockDim.x) {
        float3 centroid = {0.0f, 0.0f, 0.0f};
        for (int j = 0; j < n_points; ++j) {
            centroid.x += points[j].x;
            centroid.y += points[j].y;
            centroid.z += points[j].z;
        }
        centroid.x /= n_points;
        centroid.y /= n_points;
        centroid.z /= n_points;

        local_sum += dist2(points[i], centroid);
    }

    shared_sum[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        atomicAdd(sum, shared_sum[0]);
}

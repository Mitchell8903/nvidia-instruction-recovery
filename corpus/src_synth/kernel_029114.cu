// task: Compute covariance matrix for a point cloud (float3, `grid_group` reduction for sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points - input point cloud, n_points - number of points
// bounds: n_points must be a multiple of block size
// launch: gridDim.x * blockDim.x must be at least n_points

__device__ __forceinline__ float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator*(const float3& v, float s) {
    return make_float3(v.x * s, v.y * s, v.z * s);
}

extern "C" __global__ void kernel_entry(float* points, int n_points, float* covariance) {
    __shared__ float shared_sum[3];
    shared_sum[0] = 0.0f;
    shared_sum[1] = 0.0f;
    shared_sum[2] = 0.0f;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_points) {
        float3 point = *(float3*)(points + 3 * idx);
        shared_sum[0] += point.x;
        shared_sum[1] += point.y;
        shared_sum[2] += point.z;
    }

    __syncthreads();

    // Reduce within block
    if (threadIdx.x < blockDim.x / 2) {
        shared_sum[0] += shared_sum[blockDim.x - threadIdx.x];
        shared_sum[1] += shared_sum[blockDim.x + blockDim.x - threadIdx.x];
        shared_sum[2] += shared_sum[blockDim.x * 2 + blockDim.x - threadIdx.x];
    }

    __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0) {
        covariance[0] = shared_sum[0];
        covariance[1] = shared_sum[1];
        covariance[2] = shared_sum[2];
    }
}

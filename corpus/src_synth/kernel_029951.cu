// task: Warp-level 2D orientation test on a small set of shared points
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dot2(float2 a, float2 b) {
    return a.x * b.x + a.y * b.y;
}

__device__ float norm2(float2 v) {
    return sqrtf(dot2(v, v));
}

__device__ float angle_between(float2 a, float2 b) {
    float cos_theta = dot2(a, b) / (norm2(a) * norm2(b));
    return acosf(cos_theta);
}

extern "C" __global__ void kernel_entry(
    float* points, int num_points,
    float* angles) {

    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_points)
        return;

    float2 p1 = {points[idx * 4], points[idx * 4 + 1]};
    float2 p2 = {points[idx * 4 + 2], points[idx * 4 + 3]};

    float2 vec = make_float2(p2.x - p1.x, p2.y - p1.y);
    float angle = atan2f(vec.y, vec.x);

    angles[idx] = angle;
}

// task: Calculate the area of a polygon defined by 2D points (float2)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* areas, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points - 1) return;

    const float2 p0 = {points[idx * 4], points[idx * 4 + 1]};
    const float2 p1 = {points[(idx + 1) * 4], points[(idx + 1) * 4 + 1]};

    areas[idx] = fabsf(p0.x * p1.y - p1.x * p0.y) / 2.0f;
}

// task: WTA disparity selection with left-right consistency check (float costs to int16 disparity)
// injection_type: safe

#include <cuda_runtime.h>

__device__ short select_disparity(float cost, float right_cost) {
    if (cost <= right_cost) return __float2int_rn(cost);
    else return __float2int_rn(right_cost);
}

extern "C" __global__ void kernel_entry(
    const float* left_costs,
    const float* right_costs,
    short* disparities,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = idx % width;
    int y = idx / width;

    float left_cost = left_costs[idx];
    float right_cost = right_costs[y * width + (width - 1 - x)];

    disparities[idx] = select_disparity(left_cost, right_cost);
}

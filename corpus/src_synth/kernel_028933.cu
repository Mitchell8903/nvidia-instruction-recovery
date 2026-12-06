// task: Apply 2D translation to points (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* points - input array of 2D points (x, y)
// bounds: points is at least gridDim.x * blockDim.x * 2 elements long
// launch: gridDim.x * blockDim.x should be the number of points

__device__ void apply_translation(float& x, float& y, const float dx, const float dy) {
    x += dx;
    y += dy;
}

extern "C" __global__ void kernel_entry(float* points, float dx, float dy) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float& x = points[idx * 2];
        float& y = points[idx * 2 + 1];
        apply_translation(x, y, dx, dy);
    }
}

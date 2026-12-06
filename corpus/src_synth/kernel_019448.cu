// task: Subpixel refinement using epipolar constraint (float costs, geometry guided)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cost_map: input cost map, grid size (w, h), subpixel offset (x_off, y_off)
// bounds: 0 <= x < w, 0 <= y < h, 0 <= x_off < 1, 0 <= y_off < 1
// launch: (w + 32 - 1) / 32, (h + 32 - 1) / 32

__device__ float interpolate_cost(float* cost_map, int w, int h, float x, float y) {
    int ix = __float2int_rz(x);
    int iy = __float2int_rz(y);
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= w-1 || iy < 0 || iy >= h-1) return 0.0f;

    float c00 = cost_map[iy * w + ix];
    float c10 = cost_map[iy * w + ix + 1];
    float c01 = cost_map[(iy + 1) * w + ix];
    float c11 = cost_map[(iy + 1) * w + ix + 1];

    return (1.0f - fx) * (1.0f - fy) * c00 +
           fx * (1.0f - fy) * c10 +
           (1.0f - fx) * fy * c01 +
           fx * fy * c11;
}

extern "C" __global__ void kernel_entry(float* cost_map, int w, int h, float x_off, float y_off) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    float refined_cost = interpolate_cost(cost_map, w, h, x + x_off, y + y_off);
    cost_map[y * w + x + 1] = refined_cost; // Out-of-bounds write here
}

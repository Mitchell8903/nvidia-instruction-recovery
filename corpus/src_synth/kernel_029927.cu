// task: Compute 2D orientation test for float points (p1, p2, p3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p1[0-3] - coordinates of point 1 (float)
// bounds: none
// launch: any
extern "C" __global__ void kernel_entry(float *out, const float *p1, const float *p2, const float *p3) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4) return;

    float x1 = p1[idx];
    float y1 = p1[idx + 4];
    float x2 = p2[idx];
    float y2 = p2[idx + 4];
    float x3 = p3[idx];
    float y3 = p3[idx + 4];

    __syncthreads(); // Remove this barrier to introduce the race

    float orientation = (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
    out[idx] = orientation;
}

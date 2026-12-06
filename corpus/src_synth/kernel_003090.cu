// task: Compute barycentric coordinates for a point in a triangle (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p - input point, v0-v2 - vertices of the triangle
// bounds: All inputs are valid floats.
// launch: Any grid/block size, assuming all pointers and sizes are correctly set up.

extern "C" __global__ void kernel_entry(const float* p, const float* v0, const float* v1, const float* v2, float* bary) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid < 3) {
        float px = p[tid];
        float py = p[3 + tid];

        float v0x = v0[tid];
        float v0y = v0[3 + tid];
        float v1x = v1[tid];
        float v1y = v1[3 + tid];
        float v2x = v2[tid];
        float v2y = v2[3 + tid];

        float den = (v1y - v2y) * (v0x - v2x) + (v2x - v1x) * (v0y - v2y);

        if (den != 0.0f) {
            bary[tid] = ((v1y - v2y) * (px - v2x) + (v2x - v1x) * (py - v2y)) / den;
            bary[3 + tid] = ((v2y - v0y) * (px - v2x) + (v0x - v2x) * (py - v2y)) / den;
        } else {
            bary[tid] = 0.0f;
            bary[3 + tid] = 0.0f;
        }
    }

    __syncthreads();

    if (tid < 3) {
        float px = p[tid];
        float py = p[3 + tid];

        float v0x = v0[tid];
        float v0y = v0[3 + tid];
        float v1x = v1[tid];
        float v1y = v1[3 + tid];
        float v2x = v2[tid];
        float v2y = v2[3 + tid];

        float den = (v1y - v2y) * (v0x - v2x) + (v2x - v1x) * (v0y - v2y);

        if (den != 0.0f) {
            bary[tid] = ((v1y - v2y) * (px - v2x) + (v2x - v1x) * (py - v2y)) / den;
            bary[3 + tid] = ((v2y - v0y) * (px - v2x) + (v0x - v2x) * (py - v2y)) / den;
        } else {
            bary[tid] = 0.0f;
            bary[3 + tid] = 0.0f;
        }
    }
}

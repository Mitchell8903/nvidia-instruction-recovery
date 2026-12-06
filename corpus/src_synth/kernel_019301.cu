// task: Disparity map blending (float, two maps with alpha)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_out - output disparity map (out)
//         h_map1 - first input disparity map
//         h_map2 - second input disparity map
//         h_alpha - alpha value for blending
// bounds: h_map1 and h_map2 have the same dimensions
// launch: grid stride loop, block size must be 1x1

__device__ float blend(float v1, float v2, float alpha) {
    return (1.0f - alpha) * v1 + alpha * v2;
}

extern "C" __global__ void kernel_entry(float* d_out, const float* h_map1, const float* h_map2, float alpha) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x;

    if (idx >= gridDim.x * gridDim.y) return;

    float v1 = h_map1[idx];
    float v2 = h_map2[idx];

    d_out[idx] = blend(v1, v2, alpha);
}

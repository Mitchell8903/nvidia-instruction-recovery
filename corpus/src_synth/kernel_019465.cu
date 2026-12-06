// task: Disparity map fusion with weighted average (float, two maps, confidence weights)
// injection_type: safe

#include <cuda_runtime.h>

// args:   map1: input disparity map 1, map2: input disparity map 2, weights: confidence weights, result: output fused map
// bounds: map1 and map2 must have the same dimensions, weights must have the same dimensions as map1, result must have the same dimensions as map1
// launch: grid-stride loop over pixels

__device__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : (a / b);
}

extern "C" __global__ void kernel_entry(float* map1, float* map2, float* weights, float* result, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long linearIdx = static_cast<long long>(idy) * width + idx;

        float weight1 = weights[linearIdx];
        float weight2 = weights[linearIdx];

        result[linearIdx] = safe_div((map1[linearIdx] * weight1 + map2[linearIdx] * weight2), (weight1 + weight2));
    }
}

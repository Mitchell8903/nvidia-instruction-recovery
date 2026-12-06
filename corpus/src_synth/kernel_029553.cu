// task: Blend two sets of vertex colors (float4) based on a weight (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   c1 - first set of vertex colors (float4)
// bounds: 0 <= idx < N, 0 <= weight <= 1
// launch: N threads, 1 block

__device__ float4 blendColors(float4 c1, float4 c2, float weight) {
    return make_float4(
        c1.x * weight + c2.x * (1.0f - weight),
        c1.y * weight + c2.y * (1.0f - weight),
        c1.z * weight + c2.z * (1.0f - weight),
        c1.w * weight + c2.w * (1.0f - weight)
    );
}

extern "C" __global__ void kernel_entry(float4* output, float4* colors1, float4* colors2, float* weights, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = blendColors(colors1[idx], colors2[idx], weights[idx]);
    }
}

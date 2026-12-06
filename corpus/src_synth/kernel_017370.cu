// task: Apply a smoothstep function to blend values (float edge0, edge1, x, float output)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   edge0 - lower edge of the transition, edge1 - upper edge of the transition, x - value to be smoothed, output - pointer to store the result
// bounds: edge0 <= edge1, 0.0 <= x <= 1.0
// launch: grid stride loop, each thread computes one output

__device__ float smoothstep(float edge0, float edge1, float x) {
    if (x < edge0) return 0.0f;
    if (x >= edge1) return 1.0f;
    float t = (x - edge0) / (edge1 - edge0);
    return t * t * (3.0f - 2.0f * t);
}

extern "C" __global__ void kernel_entry(float edge0, float edge1, float x, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        output[0] = smoothstep(edge0, edge1, x);
    }
}

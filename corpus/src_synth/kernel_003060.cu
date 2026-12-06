// task: Evaluate procedural texture for material parameter (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float3 coord - Texture coordinates in [0, 1)
// bounds: coord.x and coord.y are within [0, 1)
// launch: grid-stride loop with block size (16, 16, 1), multiple blocks

__device__ float evaluateTexture(float2 coord) {
    // Example procedural texture function: simple checkerboard pattern
    int x = __float2int_rn(coord.x * 8.0f);
    int y = __float2int_rn(coord.y * 8.0f);
    return (x + y) % 2 == 0 ? 1.0f : 0.5f;
}

extern "C" __global__ void kernel_entry(float* output, float2* coords, int count) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        float2 coord = coords[tid];
        float value = evaluateTexture(coord);
        output[tid] = value;
    }
}

// task: Generate chart packing for lightmap UVs (float2, atlas generation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputUVs: float2* - Array of input UVs to pack.
//         numUVs: int   - Number of UVs in the array.
//         outputAtlas: float2* - Output buffer for packed atlas coordinates.
// bounds: 0 <= i < numUVs
// launch: grid-stride loop, any positive block size and grid size

__device__ float2 clampToAtlas(float2 uv) {
    return make_float2(max(0.0f, min(uv.x, 1.0f)), max(0.0f, min(uv.y, 1.0f)));
}

extern "C" __global__ void kernel_entry(float2* inputUVs, int numUVs, float2* outputAtlas) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numUVs)) return;

    float2 uv = inputUVs[idx];
    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence
    outputAtlas[idx] = clampToAtlas(uv);
}

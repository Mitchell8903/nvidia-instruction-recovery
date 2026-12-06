// task: Compute per-vertex material properties (float4) from a material texture
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   matTex: pointer to material texture, vertexCount: number of vertices
// bounds: matTex points to valid memory for at least vertexCount * 16 bytes (4 floats per vertex)
// launch: grid-stride loop over vertices

__device__ float4 sampleMaterialTexture(const float* matTex, int index) {
    const int baseIndex = index * 4;
    return make_float4(
        matTex[baseIndex],
        matTex[baseIndex + 1],
        matTex[baseIndex + 2],
        matTex[baseIndex + 3]
    );
}

extern "C" __global__ void kernel_entry(const float* matTex, float4* outProps, int vertexCount) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int vid = tid + bid * blockDim.x;

    if (vid >= vertexCount) return;

    // Inject WAW data race
    outProps[vid].x = sampleMaterialTexture(matTex, vid).x;  // Non-atomic write
}

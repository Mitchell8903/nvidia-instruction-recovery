// task: Split triangles into four new triangles (float3, uint indices)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a,b,c: vertices of the triangle (float3), i,j,k: indices (uint)
// bounds: none
// launch: grid-stride loop over triangles

extern "C" __global__ void kernel_entry(float3* out, const float3* in, const uint* indices) {
    uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= indices[0]) return; // Assuming the first index is the number of triangles

    uint idx = indices[tid];
    float3 v1 = in[idx];
    float3 v2 = in[idx + 1]; // Out-of-bounds read here
    float3 v3 = in[idx + 2];

    out[idx * 4] = v1;
    out[idx * 4 + 1] = make_float3((v1.x + v2.x) / 2.0f, (v1.y + v2.y) / 2.0f, (v1.z + v2.z) / 2.0f);
    out[idx * 4 + 2] = make_float3((v1.x + v3.x) / 2.0f, (v1.y + v3.y) / 2.0f, (v1.z + v3.z) / 2.0f);
    out[idx * 4 + 3] = make_float3((v2.x + v3.x) / 2.0f, (v2.y + v3.y) / 2.0f, (v2.z + v3.z) / 2.0f);
}

// task: Compute cross product of two float3 vectors (float3 v1, v2, float3 result)
// injection_type: safe

#include <cuda_runtime.h>

// args:   v1: first vector, v2: second vector, result: output vector to store the cross product
// bounds: none
// launch: 1D grid-stride loop over elements (one element per thread)
extern "C" __global__ void kernel_entry(float3* v1, float3* v2, float3* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return; // Only process the three components of a float3

    switch (idx) {
        case 0: result[0].x = v1[0].y * v2[0].z - v1[0].z * v2[0].y; break;
        case 1: result[0].y = v1[0].z * v2[0].x - v1[0].x * v2[0].z; break;
        case 2: result[0].z = v1[0].x * v2[0].y - v1[0].y * v2[0].x; break;
    }
}

// task: Apply a global electric field to atom charges (float, force accumulation).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* fCharge, float3* fField, float4* fForce) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    fForce[idx].x = 0.0f;
    fForce[idx].y = 0.0f;
    fForce[idx].z = 0.0f;
    fForce[idx].w = 0.0f;

    float charge = fCharge[idx];
    float3 field = fField[0];

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    fForce[idx].x += charge * field.x;
    fForce[idx].y += charge * field.y;
    fForce[idx].z += charge * field.z;
}

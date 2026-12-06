// task: Evaluate emissive material contribution (float3 emission_color, float emission_strength).
// injection_type: safe

#include <cuda_runtime.h>

// args:   emission_color - RGBA color of the emitter, emission_strength - factor to scale emission by
// bounds: none
// launch: grid-stride loop over all threads

__device__ float3 multiply_float3(float3 a, float b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}

extern "C" __global__ void kernel_entry(float3* output, const float3 emission_color, const float emission_strength) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float3 result = multiply_float3(emission_color, emission_strength);
    output[idx] = result;
}

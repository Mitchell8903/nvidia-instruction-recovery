// task: Color mesh vertices based on scalar field values (float to float4)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vertices: Pointer to input vertex positions (float3), nverts: Number of vertices, values: Pointer to input scalar field values (float), output: Pointer to output vertex colors (float4)
// bounds: 0 <= i < nverts for all accesses
// launch: Grid-stride loop with each thread processing a single vertex

__device__ float rgb(float value) {
    // Simple linear color mapping from scalar value to RGB
    float r = fminf(fmaxf(value * 2.0f - 1.5f, 0.0f), 1.0f);
    float g = fminf(fmaxf(value * 2.0f - 1.0f, 0.0f), 1.0f);
    float b = fminf(fmaxf(value * 2.0f - 0.5f, 0.0f), 1.0f);
    return r;
}

extern "C" __global__ void kernel_entry(float3* vertices, int nverts, float* values, float4* output) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nverts) return;

    float v = values[tid];
    output[0] = make_float4(rgb(v), rgb(v), rgb(v), 1.0f); // Removed thread index
}

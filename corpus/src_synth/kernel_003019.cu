// task: Sample directional light source (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   out: output array for sampled values, lightDir: direction of the light source, numSamples: number of samples to generate
// bounds: out must be at least numSamples in size
// launch: gridDim.x * blockDim.x >= numSamples

extern "C" __global__ void kernel_entry(float* out, const float3* lightDir, int numSamples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples) return;

    float x = __sinf(idx * 0.1f);
    float y = __cosf(idx * 0.1f);
    float z = __sinf((idx + 1.0f) * 0.1f);

    out[idx] = x * lightDir[0].x + y * lightDir[0].y + z * lightDir[0].z;
}

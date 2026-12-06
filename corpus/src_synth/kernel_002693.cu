// task: Evaluate GGX microfacet distribution (float NdotH, float roughness, float output_D).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   NdotH - cosine of the angle between normal and half-vector (0 to 1)
// bounds: NdotH >= 0, NdotH <= 1, roughness > 0
// launch: grid-stride loop over elements in output_D

__device__ float GGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float numerator = a2;
    float denominator = (NdotH * NdotH * (a2 - 1.0f) + 1.0f);
    return numerator / (M_PI * denominator * denominator);
}

extern "C" __global__ void kernel_entry(float* output_D, const float* NdotHs, const float* roughnesses, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float NdotH = NdotHs[idx];
    float roughness = roughnesses[idx];

    output_D[idx] = GGX(NdotH, roughness);
}

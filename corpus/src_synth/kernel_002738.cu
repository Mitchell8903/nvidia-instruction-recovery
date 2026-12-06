// task: Evaluate Microfacet DFG term for PBR (float NdotV, float NdotL, float roughness, float output_DFG).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float fresnelSchlick(float f0, float cosTheta) {
    return f0 + (1.0f - f0) * pow(1.0f - cosTheta, 5.0f);
}

__device__ float microfacetDFG(float NdotV, float NdotL, float roughness) {
    if (NdotV <= 0.0f || NdotL <= 0.0f) return 0.0f;

    const float alpha = roughness * roughness;
    const float alpha2 = alpha * alpha;
    const float cosThetaV2 = NdotV * NdotV;
    const float cosThetaL2 = NdotL * NdotL;

    const float num = alpha2;
    const float denom = (cosThetaV2 * (alpha2 - 1.0f) + 1.0f) *
                        (cosThetaL2 * (alpha2 - 1.0f) + 1.0f);

    return num / denom;
}

extern "C" __global__ void kernel_entry(float NdotV, float NdotL, float roughness, float* output_DFG) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 1) return; // Only evaluate for one thread

    const float dfg = microfacetDFG(NdotV, NdotL, roughness);
    // Removed __syncthreads()
    output_DFG[0] = dfg;
}

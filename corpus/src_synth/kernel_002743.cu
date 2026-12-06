// task: Compute Fresnel reflectance using Schlick's approximation (float NdotV, float F0, float output_F).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   NdotV: normal dot view direction, F0: incident reflectance at normal incidence, output_F: output reflectance
// bounds: NdotV in [0, 1], F0 in [0, 1]
// launch: grid-stride loop

__device__ float fresnelSchlick(float NdotV, float F0) {
    float f = pow(1.0f - NdotV, 5.0f);
    return F0 + (1.0f - F0) * f;
}

extern "C" __global__ void kernel_entry(float* NdotVs, float* F0s, float* outputs, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_elements) return;
    
    float NdotV = NdotVs[idx];
    float F0 = F0s[idx];
    
    float output_F = fresnelSchlick(NdotV, F0);
    
    outputs[idx] = output_F; // Vulnerability: remove atomicWrite
}

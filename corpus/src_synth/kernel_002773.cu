// task: Compute geometric term (G) for microfacet BRDF (float NdotL, float NdotV, float roughness, float output_G).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   NdotL (float): dot product of normal and light direction
//         NdotV (float): dot product of normal and view direction
//         roughness (float): surface roughness
//         output_G (float*): pointer to store the computed geometric term G
// bounds: 0.0 <= NdotL, NdotV <= 1.0; 0.0 < roughness <= 1.0
// launch: Each thread processes one element of output_G

extern "C" __global__ void kernel_entry(float NdotL, float NdotV, float roughness, float* output_G) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    float G;

    // Compute geometric term G for microfacet BRDF
    if (NdotL > 0.0f && NdotV > 0.0f) {
        float alpha = roughness * roughness;
        float a2 = alpha * alpha;
        float NdotH = sqrt(NdotL * NdotV);
        float HdotL = NdotL / NdotH;
        float HdotV = NdotV / NdotH;
        G = (a2 + 1.0f) * (1.0f / (3.14159265358979323846f * a2 * NdotH * NdotH));
        G *= HdotL * HdotV;
    } else {
        G = 0.0f;
    }

    // Remove the synchronization barrier to introduce WAR race
    output_G[idx] = G;  // Write phase
    __syncthreads();   // Missing barrier before read phase
}

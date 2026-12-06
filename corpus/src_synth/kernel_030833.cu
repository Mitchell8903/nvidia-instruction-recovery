// task: Material scattering coefficient calculation from roughness (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float fresnelSchlick(float cosTheta) {
    float r0 = 0.04f;
    return r0 + (1.0f - r0) * pow(1.0f - cosTheta, 5);
}

__device__ float calculateScatteringCoefficient(float roughness, float cosTheta) {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float denom = 1.0f + alpha2 * (3.535f * cosTheta - 2.474f);
    return (alpha2 + 1.0f) / denom;
}

extern "C" __global__ void kernel_entry(float* roughness, float* scatteringCoefficients, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float cosTheta = __sinf(30.0f); // Example value, replace with actual calculation
    scatteringCoefficients[idx] = calculateScatteringCoefficient(roughness[idx], cosTheta);
}

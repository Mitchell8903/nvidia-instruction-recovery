// task: Generate samples on a hemisphere using importance sampling for BRDF (float3 normal, float3 view_dir, float roughness, float2 uniform_samples).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* out, const float3 normal, const float3 view_dir, const float roughness, const float2 uniform_samples) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx >= blockDim.x * gridDim.x) return;

    // Importance sampling for BRDF
    float u1 = uniform_samples.x;
    float u2 = uniform_samples.y;
    float phi = 2.0f * M_PI * u1;
    float cos_theta = sqrt(1.0f - pow(roughness, 4.0f) * (1.0f - u2));
    float sin_theta = sqrt(1.0f - cos_theta * cos_theta);

    float3 local_half_dir = make_float3(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
    float3 half_dir = make_float3(
        normal.x * local_half_dir.x + view_dir.x * local_half_dir.z,
        normal.y * local_half_dir.y + view_dir.y * local_half_dir.z,
        normal.z * local_half_dir.z - normal.x * local_half_dir.x - normal.y * local_half_dir.y
    );

    __syncthreads();  // Remove this line to introduce the race

    out[idx] = half_dir;
}

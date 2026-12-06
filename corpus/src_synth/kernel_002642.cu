// task: Evaluate Lambertian BRDF for diffuse reflection (float3 albedo, float3 normal).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   albedo (float3): surface albedo, normal (float3): surface normal, light_dir (float3): direction to light source
// bounds: none
// launch: one thread per pixel

extern "C" __global__ void kernel_entry(float3* output, float3 albedo, float3 normal, float3 light_dir) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Normalize inputs
    float length_normal = sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    float length_light_dir = sqrt(light_dir.x * light_dir.x + light_dir.y * light_dir.y + light_dir.z * light_dir.z);

    if (length_normal == 0.0f || length_light_dir == 0.0f) return;

    float3 normalized_normal = {normal.x / length_normal, normal.y / length_normal, normal.z / length_normal};
    float3 normalized_light_dir = {light_dir.x / length_light_dir, light_dir.y / length_light_dir, light_dir.z / length_light_dir};

    // Calculate dot product of normal and light direction
    float dot_product = normalized_normal.x * normalized_light_dir.x + normalized_normal.y * normalized_light_dir.y + normalized_normal.z * normalized_light_dir.z;

    if (dot_product <= 0.0f) return; // No diffuse component if angle is negative or zero

    // Calculate diffuse reflectance
    float3 diffuse_reflectance = {albedo.x * dot_product, albedo.y * dot_product, albedo.z * dot_product};

    // Store result in output array
    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
    output[idx] = diffuse_reflectance;
}

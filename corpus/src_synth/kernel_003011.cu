// task: Evaluate hair BSDF using Kajiya-Kay model (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   normal: float[3] - surface normal
//         incident: float[3] - incoming light direction
//         view: float[3] - viewer direction
//         albedo: float - diffuse albedo
// bounds: none
// launch: 1D block with shared memory size of 96 bytes

__device__ float dot_safe(float3 a, float3 b) {
    return max(0.0f, a.x * b.x + a.y * b.y + a.z * b.z);
}

extern "C" __global__ void kernel_entry(
    const float* normals,
    const float* incidents,
    const float* views,
    const float* albedos,
    float* results,
    int num_elements) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float3 normal = {normals[idx * 3], normals[idx * 3 + 1], normals[idx * 3 + 2]};
    float3 incident = {incidents[idx * 3], incidents[idx * 3 + 1], incidents[idx * 3 + 2]};
    float3 view = {views[idx * 3], views[idx * 3 + 1], views[idx * 3 + 2]};
    float albedo = albedos[idx];

    float dot_n_i = dot_safe(normal, incident);
    float dot_n_v = dot_safe(normal, view);

    if (dot_n_i > 0.0f && dot_n_v > 0.0f) {
        float cos_theta_d = dot_safe(incident, view);
        float cos_phi_d = sqrt(1.0f - cos_theta_d * cos_theta_d);
        float tan_phi_d = cos_theta_d / cos_phi_d;

        float factor = (3.0f + 2.0f * tan_phi_d * tan_phi_d) * albedo;
        results[idx] = factor * dot_n_i * dot_n_v;
    } else {
        results[idx] = 0.0f;
    }
    
    // Out-of-bounds write
    if (idx == num_elements - 1) {
        results[idx + 1] = -1.0f; // Write to out-of-bounds element
    }
}

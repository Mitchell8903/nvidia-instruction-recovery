// task: Gravitational force calculation with single precision and explicit loop unrolling (float3).
// injection_type: safe

#include <cuda_runtime.h>

struct vec3 {
    float x, y, z;
};

extern "C" __global__ void kernel_entry(float* masses, float4* positions, float4* forces, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float4 pos_i = positions[idx];
    float mass_i = masses[idx];

    vec3 force_i = {0.0f, 0.0f, 0.0f};

    for (int j = 0; j < N; ++j) {
        if (idx == j) continue;

        vec3 pos_j_vec;
        pos_j_vec.x = positions[j].x - pos_i.x;
        pos_j_vec.y = positions[j].y - pos_i.y;
        pos_j_vec.z = positions[j].z - pos_i.z;

        float dist_sq = pos_j_vec.x * pos_j_vec.x + pos_j_vec.y * pos_j_vec.y + pos_j_vec.z * pos_j_vec.z;
        if (dist_sq == 0.0f) continue;

        float mass_j = masses[j];
        float3 force_j_vec;
        force_j_vec.x = pos_j_vec.x / dist_sq * ((4.0f * 6.67430e-11f * mass_i * mass_j));
        force_j_vec.y = pos_j_vec.y / dist_sq * ((4.0f * 6.67430e-11f * mass_i * mass_j));
        force_j_vec.z = pos_j_vec.z / dist_sq * ((4.0f * 6.67430e-11f * mass_i * mass_j));

        force_i.x += force_j_vec.x;
        force_i.y += force_j_vec.y;
        force_i.z += force_j_vec.z;
    }

    forces[idx] = make_float4(force_i.x, force_i.y, force_i.z, 0.0f);
}

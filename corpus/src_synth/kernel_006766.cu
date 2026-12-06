// task: Integrate particle positions using a fixed-timestep implicit method (float3, iterative).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: pointer to float3 array of particle positions
// bounds: pos is at least size num_particles
// launch: gridDim.x * blockDim.x >= num_particles

__device__ float3 add(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ float3 sub(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ float norm2(const float3& a) {
    return dot(a, a);
}

__device__ float3 scale(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

extern "C" __global__ void kernel_entry(float* pos, const int num_particles, const float dt, const float rest_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float3& p = reinterpret_cast<float3&>(pos[idx * 3]);
    __shared__ float3 s_p[2];
    s_p[threadIdx.x] = p;

    for (int iter = 0; iter < 10; ++iter) {
        float3 delta = sub(s_p[(threadIdx.x + 1) % 2], s_p[threadIdx.x]);
        float d_norm2 = norm2(delta);
        if (d_norm2 < 1e-6f) continue;
        float scale_factor = rest_length / sqrtf(d_norm2);
        float3 correction = scale(sub(s_p[(threadIdx.x + 1) % 2], p), scale_factor - 1.0f);
        s_p[threadIdx.x] = add(p, correction); // Removed __syncthreads() here
    }

    pos[idx * 3] = s_p[0].x;
    pos[idx * 3 + 1] = s_p[0].y;
    pos[idx * 3 + 2] = s_p[0].z;
}

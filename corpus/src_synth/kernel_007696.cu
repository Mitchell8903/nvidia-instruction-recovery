// task: Compute anti-aliasing forces for particle interactions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles - pointer to array of particle positions (float4)
// bounds: particles are indexed from 0 to N-1
// launch: grid stride loop, each thread computes force for one particle

__device__ float3 calculate_force(float4 p1, float4 p2) {
    float dx = p2.x - p1.x;
    float dy = p2.y - p1.y;
    float dz = p2.z - p1.z;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dist == 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
    float force = 1.0f / (dist * dist);
    return make_float3(dx * force, dy * force, dz * force);
}

extern "C" __global__ void kernel_entry(float4* particles, int N) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float4 p1 = particles[tid];
    float3 total_force = make_float3(0.0f, 0.0f, 0.0f);

    for (long long j = 0; j < N; ++j) {
        if (j == tid) continue;
        float3 force = calculate_force(p1, particles[j]);
        total_force.x += force.x;
        total_force.y += force.y;
        total_force.z += force.z;
    }

    particles[tid].w = total_force.x + total_force.y + total_force.z;  // Removed __syncthreads()
}

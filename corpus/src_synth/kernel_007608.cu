// task: Update particle velocities based on an external acceleration field (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, const float3* accelerations, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    __shared__ float4 s_accelerations[256];

    int tid = threadIdx.x;
    s_accelerations[tid] = make_float4(accelerations[idx].x, accelerations[idx].y, accelerations[idx].z, 0.0f);
    // Removed __syncthreads()

    velocities[idx * 3 + 0] += s_accelerations[tid].x;
    velocities[idx * 3 + 1] += s_accelerations[tid].y;
    velocities[idx * 3 + 2] += s_accelerations[tid].z;
}

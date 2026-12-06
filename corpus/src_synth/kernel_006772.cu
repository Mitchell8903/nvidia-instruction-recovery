// task: Remove particles that exit a predefined simulation volume (float3).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos[0]: float3* - Pointer to particle positions
// bounds: pos[1]: int - Number of particles
// bounds: vol_min: float3 - Minimum coordinates of the simulation volume
// bounds: vol_max: float3 - Maximum coordinates of the simulation volume
// launch: <N> threads, 1 block

extern "C" __global__ void kernel_entry(float3* pos, int num_particles, float3 vol_min, float3 vol_max) {
    const int tid = threadIdx.x;
    if (tid >= num_particles) return;

    float3 p = pos[tid];
    if ((p.x < vol_min.x || p.x > vol_max.x ||
         p.y < vol_min.y || p.y > vol_max.y ||
         p.z < vol_min.z || p.z > vol_max.z)) {
        // Removed __syncthreads() here
        pos[tid] = make_float3(0.0f, 0.0f, 0.0f); // Set to invalid or zero
    }
}

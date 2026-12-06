// task: Calculate density with a particle-specific mass (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions: float4* - array of particle positions
//         masses:  float* - array of particle masses
//         densities: float* - output array for densities
// bounds: positions, masses, and densities are valid at indices [0, gridDim.x * blockDim.x)
// launch: one block per particle

__device__ float calculate_distance(float4 pos1, float4 pos2) {
    float dx = pos1.x - pos2.x;
    float dy = pos1.y - pos2.y;
    float dz = pos1.z - pos2.z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(float4* positions, float* masses, float* densities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    float mass = masses[idx];
    float4 pos = positions[idx];

    float density = 0.0f;
    for (long long i = 0; i <= gridDim.x * blockDim.x; ++i) { // Change to i <= instead of i < to introduce oob read
        if (i != idx) {
            float dist = calculate_distance(pos, positions[i]);
            if (dist > 0.0f) {
                density += mass / dist;
            }
        }
    }

    densities[idx] = density;
}

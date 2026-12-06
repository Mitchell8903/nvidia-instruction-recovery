// task: Calculate the total dipole moment of the system (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: float* - Pointer to array of particle positions [x, y, z]
// bounds: particles >= 1
// launch: gridDim.x * blockDim.x == particles

__device__ float calc_dipole_moment(float3 pos) {
    return pos.x + pos.y + pos.z;
}

extern "C" __global__ void kernel_entry(float* positions, float* dipole_moments, int particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= particles) {
        return;
    }

    float3 pos;
    pos.x = positions[idx * 3];
    pos.y = positions[idx * 3 + 1];
    pos.z = positions[idx * 3 + 2];

    // WAW data race injection
    dipole_moments[0] = calc_dipole_moment(pos);  // Removed if (threadIdx.x == 0)
}

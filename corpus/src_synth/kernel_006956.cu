// task: Compute per-particle pressure components (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* press_out - output array for pressure components
//        const float* pos - input array of particle positions
//        const float* vel - input array of particle velocities
//        int nparticles - number of particles
// bounds: nparticles > 0, pos and vel arrays are at least 3*nparticles in length
// launch: gridDim.x * blockDim.x >= nparticles

__device__ float computePressure(float pos1, float pos2, float vel1, float vel2) {
    float distance = pos1 - pos2;
    return distance * (vel1 - vel2);
}

extern "C" __global__ void kernel_entry(float* press_out, const float* pos, const float* vel, int nparticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nparticles) return;

    long long i = 3 * static_cast<long long>(idx);
    long long j = 3 * static_cast<long long>((idx + 1) % nparticles);

    float pressure = computePressure(pos[i], pos[j], vel[i + 1], vel[j]); // Out-of-bounds read here
    press_out[idx] = pressure;
}

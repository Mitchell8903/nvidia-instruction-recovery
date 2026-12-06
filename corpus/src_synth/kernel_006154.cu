// task: Calculate SPH pressure forces from density and sound speed (float, `P = k * (rho - rho0)`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculatePressure(float rho, float rho0, float k) {
    return k * (rho - rho0);
}

extern "C" __global__ void kernel_entry(float* pressures, const float* densities, const float* sound_speeds, float rho0, float k, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float rho = densities[idx];
    float soundSpeed = sound_speeds[idx];
    float pressure = calculatePressure(rho, rho0, k);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    pressures[idx] = pressure;
}

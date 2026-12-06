// task: Apply velocity scaling to achieve target temperature (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   velocities: float* - input/output array of velocities
//        nParticles: int    - number of particles
// bounds: 0 <= i < nParticles
// launch: block size and grid size to cover all particles

__device__ float calculateTemperature(float* velocities, int i) {
    float vx = velocities[3 * i + 0];
    float vy = velocities[3 * i + 1];
    float vz = velocities[3 * i + 2];
    return sqrt(vx * vx + vy * vy + vz * vz);
}

__device__ void scaleVelocity(float* velocities, int i, float targetTemperature) {
    float currentTemp = calculateTemperature(velocities, i);
    if (currentTemp != 0.0f) {
        float scaleFactor = sqrt(targetTemperature / currentTemp);
        velocities[3 * i + 0] *= scaleFactor;
        velocities[3 * i + 1] *= scaleFactor;
        velocities[3 * i + 2] *= scaleFactor;
    }
}

extern "C" __global__ void kernel_entry(float* velocities, int nParticles, float targetTemperature) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= nParticles) { // Change: remove bounds check
        scaleVelocity(velocities, i, targetTemperature);
    }
}

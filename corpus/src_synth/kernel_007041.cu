// task: Reinitialize velocities to control simulation temperature (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, int numParticles, float targetTemperature) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Reinitialize velocity to control temperature
    float currentEnergy = 0.0f;
    for (int i = 0; i < 3; ++i) {
        currentEnergy += velocities[idx * 3 + i] * velocities[idx * 3 + i];
    }
    currentEnergy = sqrt(currentEnergy);

    // Calculate scaling factor
    float scale = sqrt(targetTemperature / currentEnergy);

    // Apply scaling factor to velocity
    for (int i = 0; i < 3; ++i) {
        velocities[idx * 3 + i] *= scale;
    }
}

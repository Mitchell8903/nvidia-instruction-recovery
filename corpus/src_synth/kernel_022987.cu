// task: Apply clamping boundary conditions (float) to positions while ensuring velocity remains within bounds.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - float* to positions, vel - float* to velocities, bounds - const float* to bounds, numParticles - int number of particles
// bounds: bounds[0] = minPos, bounds[1] = maxPos, bounds[2] = minVel, bounds[3] = maxVel
// launch: (numParticles + 255) / 256

__device__ void clamp(float& value, const float& minValue, const float& maxValue) {
    if (value < minValue) value = minValue;
    else if (value > maxValue) value = maxValue;
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* bounds, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numParticles) return;

    clamp(vel[idx], bounds[2], bounds[3]); // Swap the order of read and write
    clamp(pos[idx], bounds[0], bounds[1]);
}

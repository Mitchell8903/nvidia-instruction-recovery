// task: Calculate vehicle specific power for acceleration (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculateVehiclePower(float mass, float acceleration) {
    const float g = 9.81f; // Acceleration due to gravity in m/s^2
    return mass * acceleration * g;
}

extern "C" __global__ void kernel_entry(float* masses, float* accelerations, float* powers, int numVehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numVehicles) {
        float mass = masses[idx];
        float acceleration = accelerations[idx];
        powers[idx] = calculateVehiclePower(mass, acceleration);
    }
}

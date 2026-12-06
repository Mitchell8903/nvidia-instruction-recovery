// task: Compute N robot's gravitational torque vector using FK (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* torques, float* masses, float* positions, float* orientations, int numRobots) {
    int robotId = blockIdx.x * blockDim.x + threadIdx.x;
    if (robotId >= numRobots) return;

    // Initialize torque vector to zero
    torques[3 * robotId] = 0.0f;
    torques[3 * robotId + 1] = 0.0f;
    torques[3 * robotId + 2] = 0.0f;

    // Compute gravitational torque for each robot
    float mass = masses[robotId];
    float* pos = &positions[3 * robotId];
    float* orient = &orientations[4 * robotId];

    // Gravitational constant (for simplicity, using a fixed value)
    const float G = 9.81f;

    // Compute gravitational torque
    torques[3 * robotId] += -mass * G * pos[2];
    torques[3 * robotId + 1] += -mass * G * pos[0]; // oob read: pos[4]
    torques[3 * robotId + 2] += mass * G * pos[1];

    // Synchronize to ensure all writes are visible
    __syncthreads();
}

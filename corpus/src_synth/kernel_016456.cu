// task: Calculate agent separation force with limited perception angle (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* forces - output array of forces, const float* positions - input array of positions, const float* angles - input array of angles, int count - number of agents, float perceptionAngle - maximum perceptible angle, float agentRadius - radius of an agent
// bounds: count > 0, perceptionAngle > 0.0f, agentRadius >= 0.0f
// launch: at least one block per agent

extern "C" __global__ void kernel_entry(float* forces, const float* positions, const float* angles, int count, float perceptionAngle, float agentRadius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float forceX = 0.0f;
    float forceY = 0.0f;

    for (int j = 0; j < count; ++j) {
        if (j == idx) continue;

        float dx = positions[j * 2] - positions[idx * 2];
        float dy = positions[j * 2 + 1] - positions[idx * 2 + 1];

        long long distSquared = static_cast<long long>(dx) * dx + static_cast<long long>(dy) * dy;
        if (distSquared == 0) continue;

        float distance = sqrtf(distSquared);
        if (distance > agentRadius) {
            float angleToOther = atan2f(dy, dx);
            float differenceAngle = fabs(angles[idx] - angleToOther);

            if (differenceAngle <= perceptionAngle || differenceAngle >= (2.0f * M_PI - perceptionAngle)) {
                float forceMagnitude = 1.0f / distance;
                forceX += dx * forceMagnitude;
                forceY += dy * forceMagnitude;
            }
        }
    }

    // Removed __syncthreads() to introduce a RAW race
    forces[idx * 2] = forceX;
    forces[idx * 2 + 1] = forceY;
}

// task: Apply an impulse to a rigid body at a specific point (float, update linear and angular velocity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   force (3 floats), pos (3 floats), mass (1 float), linVel (3 floats), angVel (4 floats)
// bounds: None
// launch: None

__device__ void applyImpulse(float* linVel, float* angVel, const float* force, const float* pos, float mass) {
    // Calculate linear impulse contribution
    for (int i = 0; i < 3; ++i) {
        linVel[i] += force[i] / mass;
    }

    // Calculate angular impulse contribution
    float r1 = pos[0], r2 = pos[1], r3 = pos[2];
    angVel[0] += (r2 * force[2] - r3 * force[1]) / (mass * (r1*r1 + r2*r2 + r3*r3));
    angVel[1] += (r3 * force[0] - r1 * force[2]) / (mass * (r1*r1 + r2*r2 + r3*r3));
    angVel[2] += (r1 * force[1] - r2 * force[0]) / (mass * (r1*r1 + r2*r2 + r3*r3));
}

extern "C" __global__ void kernel_entry(float* linVel, float* angVel, const float* force, const float* pos, float mass) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) { // Assuming exactly one impulse to apply
        applyImpulse(linVel, angVel, force, pos, mass);
    }
}

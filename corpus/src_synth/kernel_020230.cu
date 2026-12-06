// task: Update angular momenta for rigid bodies (double, torque calculation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   bodies: array of rigid body data, each with position, velocity, angular momentum, and torque
// bounds: bodies is a valid pointer to an array of size numBodies
// launch: (numBodies, 1, 1)

extern "C" __global__ void kernel_entry(double* bodies, int numBodies) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numBodies) {
        double* body = &bodies[idx * 7];
        double torque = body[6];
        double angularMomentum[3] = {body[3], body[4], body[5]};
        for (int i = 0; i < 3; ++i) {
            angularMomentum[i] += torque * i; // Simplified torque calculation
        }
        body[3] = angularMomentum[0];
        body[4] = angularMomentum[1];
        body[5] = angularMomentum[2];
    }
}

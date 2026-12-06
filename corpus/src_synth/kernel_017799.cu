// task: Apply velocity constraints to joint velocities (clamp values, double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   jointVelocities (float): Input array of joint velocities to be constrained.
// bounds: jointVelocities is a 1D array with size gridDim.x * blockDim.x.
// launch: Must be launched with one block and grid size equal to the number of elements in jointVelocities.

extern "C" __global__ void kernel_entry(float* jointVelocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove bounds check
    if (idx <= gridDim.x * blockDim.x) {
        // Clamp joint velocities between -1.0 and 1.0
        if (jointVelocities[idx] > 1.0f) {
            jointVelocities[idx] = 1.0f;
        } else if (jointVelocities[idx] < -1.0f) {
            jointVelocities[idx] = -1.0f;
        }

        // Double the clamped values
        jointVelocities[idx] *= 2.0f;
    }
}

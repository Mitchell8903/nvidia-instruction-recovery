// task: Compute dihedral forces using shared memory lookup table for parameters (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   angles: input angle values
// bounds: angles are in the range [0, 360)
// launch: 1D block size is number of angles to process

__device__ float lookup_table[360];

extern "C" __global__ void kernel_entry(float* angles, float* forces, int num_angles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_angles) return;

    // Ensure angle is within bounds
    float angle = angles[idx];
    if (angle < 0.0f || angle >= 360.0f) return;

    // Normalize angle to range [0, 90)
    angle = fmodf(angle, 180.0f);
    if (angle > 90.0f) angle = 180.0f - angle;

    // Compute the index for lookup table
    int lookup_idx = static_cast<int>(angle * (360 / 90.0f));
    
    // Ensure lookup index is within bounds
    if (lookup_idx >= 360) return;

    // Lookup force from shared memory
    float force = lookup_table[lookup_idx + 1];  // Out-of-bounds read

    // Store the result
    forces[idx] = force;
}

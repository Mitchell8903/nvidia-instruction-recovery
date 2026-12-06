// task: Compute forces on fixed atoms (zero out for non-fixed) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* forces, const float* positions, const char* fixed_flags, int num_atoms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_atoms) return;

    if (fixed_flags[idx] != 0) {
        forces[3 * idx] = 0.0f;          // Correct
        forces[3 * idx + 1] = 0.0f;      // Correct
        forces[3 * idx + 2] = 0.0f;      // Correct
    } else {
        forces[3 * idx] = positions[3 * idx];          // Correct
        forces[3 * idx + 1] = positions[3 * idx + 1];  // Correct
        forces[3 * idx + 2] = positions[3 * idx + 2];  // Correct
    }
}

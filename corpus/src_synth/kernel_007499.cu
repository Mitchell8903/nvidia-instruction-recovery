// task: Compute 3D Morton codes for `double` precision particle coordinates (int3 to ulong)
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: Pointer to an array of double triplets representing particle positions.
// bounds: particles is a valid pointer, number_of_particles is non-negative.
// launch: 1D grid-stride loop over particles.

extern "C" __global__ void kernel_entry(double* particles, unsigned long long* morton_codes, int number_of_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < number_of_particles) {
        double3 pos = {particles[idx * 3], particles[idx * 3 + 1], particles[idx * 3 + 2]};
        unsigned long long morton_code = 0;

        morton_code |= ((unsigned long long)((int)(pos.x * 4095.0)) & 0x7FF) << 21;
        morton_code |= ((unsigned long long)((int)(pos.y * 4095.0)) & 0x7FF) << 10;
        morton_code |= ((unsigned long long)((int)(pos.z * 4095.0)) & 0x3FF);

        morton_codes[idx] = morton_code;
    }
}

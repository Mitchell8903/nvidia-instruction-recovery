// task: Compute fragment ion masses for internal fragments (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* fragment_masses, const float* base_masses, int num_base_masses, float mass_step) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_base_masses)) return;

    for (int i = 1; i <= num_base_masses; ++i) { // Change from < to <=
        long long fragment_idx = idx + i * idx % num_base_masses;
        if (fragment_idx >= static_cast<long long>(num_base_masses)) break;
        fragment_masses[static_cast<int>(fragment_idx)] = base_masses[idx] + static_cast<float>(i) * mass_step; // Shift index by +1
    }
}

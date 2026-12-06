// task: Calculate system potential energy (double, gravitational).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* positions, double* masses, double* potential_energies, int num_bodies) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(num_bodies)) return;

    const double mass_i = masses[global_id];
    double potential_energy_i = 0.0;

    for (long long j = 0; j <= static_cast<long long>(num_bodies); ++j) { // Injected change
        if (j == global_id) continue;
        const double dx = positions[j * 3 + 0] - positions[global_id * 3 + 0];
        const double dy = positions[j * 3 + 1] - positions[global_id * 3 + 1];
        const double dz = positions[j * 3 + 2] - positions[global_id * 3 + 2];
        const double distance = sqrt(dx * dx + dy * dy + dz * dz);
        potential_energy_i -= mass_i * masses[j] / distance;
    }

    potential_energies[global_id] = potential_energy_i;
}

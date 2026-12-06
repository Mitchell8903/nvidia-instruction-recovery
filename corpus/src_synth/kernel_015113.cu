// task: Simulate material budget for tracking detectors (double)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double calculate_energy(double current_energy, double absorbed_energy) {
    return current_energy - absorbed_energy;
}

extern "C" __global__ void kernel_entry(double* detector_energies, int num_detectors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove bounds check
    // if (idx >= static_cast<long long>(num_detectors)) {
    //     return;
    // }

    double current_energy = detector_energies[idx];
    double absorbed_energy = 0.1 * current_energy; // Example absorption rate

    double new_energy = calculate_energy(current_energy, absorbed_energy);
    detector_energies[idx] = new_energy;

    __syncthreads();
}

// task: Deposit `float` photon energy into grid cells using `atomicAdd`.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   photons: pointer to array of photon energies [float]
//         positions: pointer to array of photon positions [int], 3D coordinates (x, y, z)
//         cell_counts: pointer to array of counts for each grid cell [int]
//         num_photons: number of photons
// bounds: photons and positions have the same length; positions are within grid bounds; cell_counts is large enough
// launch: one thread per photon

extern "C" __global__ void kernel_entry(float* photons, int3* positions, int* cell_counts, int num_photons) {
    const int photon_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (photon_idx >= num_photons) return;

    const float energy = photons[photon_idx];
    const int x = positions[photon_idx].x;
    const int y = positions[photon_idx].y;
    const int z = positions[photon_idx].z;

    const long long cell_index = static_cast<long long>(x) * cell_counts[1] + y * cell_counts[2] + z;

    // Removed __syncthreads() to introduce WAR data race
    atomicAdd(&cell_counts[cell_index], energy);
}

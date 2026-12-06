// task: Propagate `float` gamma-ray photons through a `double` density field.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_photons: input/output array of float gamma-ray photons
//         d_density: input array of double density values
//         photon_count: number of photons to propagate
//         density_size: size of the density field
// bounds: 0 <= i < density_size for valid indices in d_density and d_photons
// launch: grid stride loop over photons, each thread handles one photon

extern "C" __global__ void kernel_entry(float* d_photons, const double* d_density, int photon_count, int density_size) {
    int photon_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (photon_idx >= photon_count) return;

    float& photon = d_photons[photon_idx];
    long long pos = static_cast<long long>(photon);
    double density_at_pos = d_density[pos];

    while (pos >= 0 && pos < density_size - 1) {
        if (density_at_pos > 0.5) {
            photon += 0.1f;
            pos++;
            density_at_pos = d_density[pos];
        } else {
            break;
        }
    }

    // Introduce the WAR data race here by removing __syncthreads()
}

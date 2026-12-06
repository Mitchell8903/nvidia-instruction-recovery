// task: Compute `double` pressure from density and internal energy on a 3D grid.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_density: input device array of densities (float)
//         d_energy: input device array of internal energies (float)
//         d_pressure: output device array for pressures (double)
// bounds: 1D grid with block size (Bx, By, Bz) and grid size (Gx, Gy, Gz)
// launch: threads/block: Bx*By*Bz, blocks/grid: Gx*Gy*Gz

extern "C" __global__ void kernel_entry(const float* d_density, const float* d_energy, double* d_pressure, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                   (blockIdx.y * blockDim.y + threadIdx.y) * width +
                   (blockIdx.z * blockDim.z + threadIdx.z) * width * height;

    if (idx >= width * height * depth) {
        return;
    }

    float density = d_density[idx];
    float energy = d_energy[idx];

    // Example pressure computation: P = γ * ρ * e
    const double gamma = 1.4; // Adiabatic index for dry air
    double pressure = gamma * static_cast<double>(density) * static_cast<double>(energy);

    // Remove the syncthreads() to introduce a WAR race
    d_pressure[idx] = pressure;
}

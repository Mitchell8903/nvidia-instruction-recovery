// task: Compute electron localization function (ELF) on a grid (float, based on kinetic energy density)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T* elf_out - Output array for ELF values
//        const float* kinetic_energy_density - Input array of kinetic energy densities
// bounds: Grid size is (nx, ny, nz)
// launch: Each thread computes one element of the ELF output array
extern "C" __global__ void kernel_entry(float* elf_out, const float* kinetic_energy_density,
                                       int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    float elf_value = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx_idx = x + dx;
                int ny_idx = y + dy;
                int nz_idx = z + dz;

                if (nx_idx >= 0 && nx_idx < nx &&
                    ny_idx >= 0 && ny_idx < ny &&
                    nz_idx >= 0 && nz_idx < nz) {
                    elf_value += kinetic_energy_density[nz_idx * nx * ny + ny_idx * nx + nx_idx];
                }
            }
        }
    }

    // Inject out-of-bounds write
    elf_out[idx + 1] = elf_value;  // Shifted index by +1
}

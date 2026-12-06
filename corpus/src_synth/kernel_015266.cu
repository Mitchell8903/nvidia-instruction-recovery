// task: Interpolate `double` electrostatic potential from a grid to particle positions.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pot:    double* - input potential grid
// bounds: pot_size = (nx, ny, nz), pos: (x, y, z) in [0, 1)
// launch: 1D grid, 1D block; pot_size * nx * ny * nz elements

extern "C" __global__ void kernel_entry(double* pot, double* pos, double* result, int nx, int ny, int nz, int nparticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nparticles) return;

    double x = pos[idx * 3];
    double y = pos[idx * 3 + 1];
    double z = pos[idx * 3 + 2];

    // Clamp to grid bounds
    int ix = __float2int_rz(x * nx);
    int iy = __float2int_rz(y * ny);
    int iz = __float2int_rz(z * nz);

    // Wrap around if outside bounds
    ix = (ix + nx) % nx;
    iy = (iy + ny) % ny;
    iz = (iz + nz) % nz;

    // Trilinear interpolation coefficients
    double dx = x * nx - ix;
    double dy = y * ny - iy;
    double dz = z * nz - iz;

    // Interpolate potential values
    double p000 = pot[iz * nx * ny + iy * nx + ix];
    double p100 = pot[iz * nx * ny + iy * nx + (ix + 1) % nx];
    double p010 = pot[iz * nx * ny + (iy + 1) % ny * nx + ix];
    double p110 = pot[iz * nx * ny + (iy + 1) % ny * nx + (ix + 1) % nx];
    double p001 = pot[(iz + 1) % nz * nx * ny + iy * nx + ix];
    double p101 = pot[(iz + 1) % nz * nx * ny + iy * nx + (ix + 1) % nx];
    double p011 = pot[(iz + 1) % nz * nx * ny + (iy + 1) % ny * nx + ix];
    double p111 = pot[(iz + 1) % nz * nx * ny + (iy + 1) % ny * nx + (ix + 1) % nx];

    // WAW data race vulnerability
    result[idx] = 
        (p000 * (1 - dx) + p100 * dx) * (1 - dy) * (1 - dz) +
        (p010 * (1 - dx) + p110 * dx) * dy * (1 - dz) +
        (p001 * (1 - dx) + p101 * dx) * (1 - dy) * dz +
        (p011 * (1 - dx) + p111 * dx) * dy * dz;
}

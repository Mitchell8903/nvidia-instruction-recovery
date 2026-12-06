// task: Generate `float` initial conditions with periodic boundary conditions for cosmology.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: global x coordinate of particle (int)
//         y: global y coordinate of particle (int)
//         z: global z coordinate of particle (int)
//         nx: number of particles in the x direction (int)
//         ny: number of particles in the y direction (int)
//         nz: number of particles in the z direction (int)
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz
extern "C" __global__ void kernel_entry(float* out, int* indices, int nx, int ny, int nz) {
    int ix = indices[0];
    int iy = indices[1];
    int iz = indices[2];

    // Apply periodic boundary conditions
    int px = ix % nx;
    if (px < 0) px += nx;

    int py = iy % ny;
    if (py < 0) py += ny;

    int pz = iz % nz;
    if (pz < 0) pz += nz;

    // Calculate the output index
    int idx = iz * nx * ny + iy * nx + px;

    // Initialize the output value
    out[idx] = static_cast<float>(idx);
}

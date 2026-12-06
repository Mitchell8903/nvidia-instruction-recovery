// task: FDTD 3D update with density and bulk modulus lookup (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_density: input array of densities (float)
//         d_bulkModulus: input array of bulk moduli (float)
//         d_displacements: input/output array of displacements (float)
//         d_stresses: output array of stresses (float)
// bounds: density and bulk modulus arrays are the same size
//         displacement and stress arrays have an extra dimension for time steps
// launch: gridDim.x * blockDim.x = number of elements in density array
//         gridDim.y * blockDim.y = number of time steps

extern "C" __global__ void kernel_entry(const float* d_density, const float* d_bulkModulus, float* d_displacements, float* d_stresses, int nx, int nt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx) return;

    // Load density and bulk modulus
    float density = d_density[idx];
    float bulkModulus = d_bulkModulus[idx];

    // Compute stress using FDTD update rule
    float stress = bulkModulus * (d_displacements[idx] - d_displacements[idx + 1]); // OOB read here

    // Store stress
    d_stresses[idx + nt * nx] = stress;
}

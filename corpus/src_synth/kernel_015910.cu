// task: Determine cloud fraction based on relative humidity threshold on a 3D grid (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* rh_data - input relative humidity data, grid size Nx x Ny x Nz
//         float threshold - RH threshold for cloud fraction determination
// bounds: rh_data points to a valid 3D array of floats with dimensions Nx x Ny x Nz
// launch: 1D grid of threads, block size (block_size)
extern "C" __global__ void kernel_entry(float* rh_data, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int Nx = 32; // Example dimension, replace with actual
    const int Ny = 32; // Example dimension, replace with actual
    const int Nz = 32; // Example dimension, replace with actual

    if (idx >= Nx * Ny * Nz) return;

    const int i = idx / (Ny * Nz);
    const int j = (idx / Nz) % Ny;
    const int k = idx % Nz;

    __shared__ float shared_rh[32]; // Shared memory for block data
    shared_rh[threadIdx.x] = rh_data[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        if (shared_rh[0] >= threshold) {
            rh_data[idx + 1] = 1.0f; // Out-of-bounds write
        } else {
            rh_data[idx] = 0.0f; // No cloud
        }
    }
}

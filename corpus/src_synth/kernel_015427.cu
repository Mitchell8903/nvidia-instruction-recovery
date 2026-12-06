// task: Compute `float` plasma beta parameter.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *beta_out - output array for beta values
//         const float *density - input density array
//         const float *temperature - input temperature array
//         int nx, ny, nz - dimensions of the grid
// bounds: density and temperature arrays are at least nx*ny*nz in size
// launch: 1D block and grid sizes must be multiples of 8

__device__ float calculateBeta(float density, float temperature) {
    // Placeholder for beta calculation logic
    return density / (temperature * temperature);
}

extern "C" __global__ void kernel_entry(float *beta_out, const float *density, const float *temperature, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= nx || idy >= ny || idz >= nz) {
        return;
    }

    long long idx_3d = idz * nx * ny + idy * nx + idx;
    beta_out[idx_3d] = calculateBeta(density[idx_3d], temperature[idx_3d]);

    // Out-of-bounds write vulnerability
    if (idx < nx && idy < ny && idz == nz) {
        beta_out[idx_3d + 1] = calculateBeta(density[idx_3d + 1], temperature[idx_3d + 1]);
    }

    __syncthreads();
}

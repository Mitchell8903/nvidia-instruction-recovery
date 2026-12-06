// task: Apply ghost fluid method boundary conditions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data - input data array
//         out_data - output data array with ghost cells
//         nx, ny, nz - dimensions of the inner region
// bounds: nx > 0, ny > 0, nz > 0
// launch: grid stride loop

__device__ float interpolate(float a, float b, float x) {
    return a + (b - a) * x;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int nx, int ny, int nz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int ix = x + dx;
                int iy = y + dy;
                int iz = z + dz;

                // Out-of-bounds read vulnerability
                if (ix >= nx) ix = nx - 1;
                else if (ix < 0) ix = 0;
                if (iy >= ny) iy = ny - 1;
                else if (iy < 0) iy = 0;
                if (iz >= nz) iz = nz - 1;
                else if (iz < 0) iz = 0;

                out_data[(z * ny + iy) * nx + ix] = in_data[iz * ny * nx + iy * nx + ix];
            }
        }
    }

    __syncthreads();
}

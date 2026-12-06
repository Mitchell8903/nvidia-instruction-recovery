// task: Apply `double` periodic boundary conditions to compute 3D Fourier transform for spectral model.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double *input, double *output, int nx, int ny, int nz
// bounds: input and output arrays have dimensions [nx][ny][nz]
// launch: 1D grid-stride loop with block size (nx, ny, 1)
extern "C" __global__ void kernel_entry(double *input, double *output, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny) return;

    for (int k = 0; k < nz; ++k) {
        int idx_in = (i % nx) + ((j % ny) * nx) + (k * nx * ny);
        int idx_out = idx_in;
        output[idx_out] = input[idx_in]; // Removed atomicAdd, removed if guard
    }
}

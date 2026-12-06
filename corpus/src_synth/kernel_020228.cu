// task: Generate a 3D grid for volumetric rendering of charge density (float, normalization)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_output - output grid (float)
// bounds: d_input - input charge density grid (float), size is nx*ny*nz
// launch: 1D block with blockDim.x = 1, blockDim.y = 1, blockDim.z = 16; 1D grid with gridDim.x = ceil(nz/16)
extern "C" __global__ void kernel_entry(float *d_output, const float *d_input, int nx, int ny, int nz) {
    int z = blockIdx.x * blockDim.z + threadIdx.z;
    if (z >= nz) return;

    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            int idx = z * nx * ny + y * nx + x;
            d_output[idx] = d_input[idx + 1]; // Out-of-bounds read
        }
    }
}

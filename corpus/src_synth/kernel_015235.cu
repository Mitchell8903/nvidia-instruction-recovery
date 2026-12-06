// task: Apply `float` ghost cell values to a 3D grid from `constant memory`.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    const float* __restrict__ ghost_cells,
    float* __restrict__ output,
    int nx, int ny, int nz)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);

    // Apply ghost cell values
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int gi = ix + i;
                int gj = iy + j;
                int gk = iz + k;

                // Bounds check
                if (gi >= 0 && gi < nx && gj >= 0 && gj < ny && gk >= 0 && gk < nz) {
                    output[idx] += ghost_cells[(i + 1) * 9 + (j + 1) * 3 + k];
                }
            }
        }
    }
}

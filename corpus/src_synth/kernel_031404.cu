// task: Compute upscaled permeability for coarse grid (double, tensor averaging)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   k_coarse: Coarse permeability tensor, output, double pointer to 3x3 tensor per cell
//         k_fine: Fine permeability tensor, input, double pointer to 9x9 tensor per cell
//         grid_size_coarse: x and y dimensions of the coarse grid, int tuple (width, height)
// launch: grid_size_coarse.x * grid_size_coarse.y blocks of 1 thread each

extern "C" __global__ void kernel_entry(double** k_coarse, const double* const* k_fine, int2 grid_size_coarse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int x = idx % grid_size_coarse.x;
    int y = idx / grid_size_coarse.y;

    if (x >= grid_size_coarse.x || y >= grid_size_coarse.y) return;

    double sum[9] = {0.0};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int fine_x = x * 3 + i;
            int fine_y = y * 3 + j;
            if (fine_x >= grid_size_coarse.x * 3 || fine_y >= grid_size_coarse.y * 3) continue;
            double* k_fine_cell = const_cast<double*>(k_fine[fine_y * 9 + fine_x]);
            for (int ii = 0; ii < 3; ++ii) {
                for (int jj = 0; jj < 3; ++jj) {
                    sum[ii * 3 + jj] += k_fine_cell[ii * 3 + jj];
                }
            }
        }
    }

    double* k_coarse_cell = k_coarse[y * grid_size_coarse.x + x];
    for (int i = 0; i < 9; ++i) {
        k_coarse_cell[i] = sum[i] / 27.0;
    }
    // Injected oob_write vulnerability
    k_coarse_cell[9] = sum[8]; // Write to one past the allocated range
}

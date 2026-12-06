// task: Interpolate pressure from coarse to fine grid (double, prolongation operator)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pressure_coarse: input pressure on coarse grid, size [nx_coarse * ny_coarse]
//        nx_coarse: number of points in x-direction on coarse grid
//        ny_coarse: number of points in y-direction on coarse grid
//        pressure_fine: output pressure on fine grid, size [2*nx_coarse - 1] * [2*ny_coarse - 1]
// bounds: nx_coarse and ny_coarse must be at least 2
// launch: 1D block of 32 threads, grid stride loop over coarse grid points

extern "C" __global__ void kernel_entry(double* pressure_coarse, int nx_coarse, int ny_coarse, double* pressure_fine) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx_coarse * ny_coarse) return;

    int i_c = idx % nx_coarse;
    int j_c = idx / nx_coarse;

    for (int ii = 0; ii < 2; ++ii) {
        for (int jj = 0; jj < 2; ++jj) {
            int i_f = 2 * i_c + ii; // Shifted by +1
            int j_f = 2 * j_c + jj;

            if (i_f >= 0 && i_f < 2 * nx_coarse - 1 && j_f >= 0 && j_f < 2 * ny_coarse - 1) {
                pressure_fine[j_f * (2 * nx_coarse - 1) + i_f] = pressure_coarse[idx];
            }
        }
    }
}

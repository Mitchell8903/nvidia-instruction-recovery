// task: Calculate potential energy of many-body interactions (double, specific force field like Tersoff/Stillinger-Weber)
// injection_type: safe

#include <cuda_runtime.h>

// args:   r[i][j]: distance between particles i and j, f[i][j]: force between particles i and j, p[i]: potential energy of particle i
// bounds: 0 <= i < N, 0 <= j < N, i != j
// launch: 1D grid with block size equal to number of particles

extern "C" __global__ void kernel_entry(double *r, double *f, double *p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= blockDim.x) return;

    p[i] = 0.0;

    for (int j = 0; j < blockDim.x; ++j) {
        if (i != j) {
            double rij = r[i * blockDim.x + j];
            if (rij > 0) {
                p[i] += f[i * blockDim.x + j] / rij;
            }
        }
    }

    __syncthreads();
}

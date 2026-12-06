// task: PIC density current deposition (double, atomics)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* d_density : Output density field
//         double* d_current   : Current deposit array
//         int     nx          : Grid size in x direction
//         int     ny          : Grid size in y direction
// bounds: 0 <= i, j < nx, ny
// launch: (nx + 31) / 32 * ((ny + 31) / 32), 32

__device__ void update_density(double& density, double current) {
    // WAW data race introduced by replacing atomicAdd with a plain write
    density = current;
}

extern "C" __global__ void kernel_entry(double* d_density, double* d_current, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        update_density(d_density[j * nx + i], d_current[j * nx + i]);
    }
}

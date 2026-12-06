// task: Determine `double` atmospheric shortwave heating rate profile.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_dz: double array of grid cell heights [m]
//         p_tk: double array of air temperatures at cell centers [K]
//         p_sh: double array to store heating rates [W/m^2/s]
// bounds: uniform grid, same number of cells in all dimensions
// launch: 1D block and grid sizes must match grid size

extern "C" __global__ void kernel_entry(double* p_dz, double* p_tk, double* p_sh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= blockDim.x * gridDim.x) return;

    // Shared memory to store cell heights and temperatures
    __shared__ double sh_dz[256];
    __shared__ double sh_tk[256];

    // Load data into shared memory
    sh_dz[threadIdx.x] = p_dz[idx];
    sh_tk[threadIdx.x] = p_tk[idx];
    __syncthreads();

    // Compute heating rate using a simple model (e.g., Stefan-Boltzmann law)
    double sigma = 5.670374419E-8; // Stefan-Boltzmann constant [W/m^2/K^4]
    double sh_rate = sigma * pow(sh_tk[threadIdx.x], 4) * p_dz[idx];

    // Store the result
    if (threadIdx.x == 0) {
        p_sh[idx] = sh_rate; // Removed serialisation guard to introduce WAW race
    }
}

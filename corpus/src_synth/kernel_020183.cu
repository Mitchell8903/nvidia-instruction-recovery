// task: Calculate diffusion coefficient using Einstein relation from MSD (double, linear fit)
// injection_type: safe

#include <cuda_runtime.h>

// args:   msd_data - pointer to MSD data array (double)
// bounds: msd_data is valid for [0, n_steps * grid_size) with n_steps > 0 and grid_size > 0
// launch: block size must be at least grid_size

extern "C" __global__ void kernel_entry(double* msd_data, double* diffusion_coefficient, int n_steps, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Local storage for MSD values
    __shared__ double local_msd[256];
    local_msd[threadIdx.x] = msd_data[idx + n_steps * threadIdx.x];
    __syncthreads();

    // Compute diffusion coefficient using Einstein relation: D = kT / (6 * pi * eta * r)
    // Assuming kT and eta are known constants
    const double kT = 1.0; // Example value, replace with actual kT
    const double eta = 1.0; // Example value, replace with actual eta
    const double r = idx + 1.0; // Radius for diffusion coefficient calculation

    double msd_avg = 0.0;
    for (int i = 0; i < blockDim.x; ++i) {
        msd_avg += local_msd[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        *diffusion_coefficient = kT / (6 * M_PI * eta * r);
    }
}

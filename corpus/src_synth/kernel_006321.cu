// task: Calculate stress divergence for a continuum mechanics solver (double, finite difference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_stressDiv : output array for stress divergence
//         d_strain    : input array of strains
//         dx          : grid spacing in x direction
//         dy          : grid spacing in y direction
//         width       : number of elements in x direction
//         height      : number of elements in y direction
// bounds:   2 <= width, height <= 1024
// launch:   gridDim.x * blockDim.x >= width - 2, gridDim.y * blockDim.y >= height - 2

__device__ double divergence(double strain_xx, double strain_xy, double strain_yx, double strain_yy) {
    return strain_xx + strain_yy;
}

extern "C" __global__ void kernel_entry(double* d_stressDiv, const double* d_strain, double dx, double dy, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    long long y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x < width - 1 && y < height - 1) {
        double strain_xx = d_strain[(y * width + x) * 4];
        double strain_xy = d_strain[(y * width + x) * 4 + 1];
        double strain_yx = d_strain[(y * width + x) * 4 + 2];
        double strain_yy = d_strain[(y * width + x) * 4 + 3];

        __syncthreads(); // Removed from here
        double div = divergence(strain_xx, strain_xy, strain_yx, strain_yy);
        d_stressDiv[y * (width - 2) + x] = div; // Race condition introduced here
    }
}

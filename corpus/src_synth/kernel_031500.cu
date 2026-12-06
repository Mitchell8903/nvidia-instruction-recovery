// task: Apply local grid refinement (LGR) interpolation (double, fine grid values from coarse)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   coarse_values - pointer to input coarse grid values, type double
//         fine_values - pointer to output fine grid values, type double
//         num_coarse  - number of elements in the coarse grid, int
//         num_fine    - number of elements in the fine grid, int
// bounds: num_coarse > 0, num_fine > 0, num_fine is a multiple of num_coarse
// launch: threads per block = (num_coarse + 255) / 256, blocks per grid = (num_fine + 255) / 256

extern "C" __global__ void kernel_entry(const double* coarse_values, double* fine_values, int num_coarse, int num_fine) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_fine) return;

    const long long coarse_idx = idx / 3; // Assuming a factor of 3 refinement
    const double f = static_cast<double>(idx % 3);

    fine_values[idx] = (1.0 - f) * coarse_values[coarse_idx] + f * coarse_values[coarse_idx + 1]; // Missing __syncthreads()
}

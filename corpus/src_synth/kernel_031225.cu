// task: Discretize diffusion term (double, 3D stencil, fused multiply-add)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_field : const double* - Input field values
//         output_field : double* - Output field values
//         grid_dim : int3 - Grid dimensions (x, y, z)
// bounds: 0 <= x < grid_dim.x, 0 <= y < grid_dim.y, 0 <= z < grid_dim.z
// launch: 1D grid with block size of 1

extern "C" __global__ void kernel_entry(const double* input_field, double* output_field, int3 grid_dim) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= grid_dim.x) return;

    const long long linear_idx = x;
    double diffusion_value = 0.0;

    if (x > 0 && x < grid_dim.x - 1) {
        diffusion_value += input_field[linear_idx - 1];
    }
    if (x < grid_dim.x - 1) {
        diffusion_value += input_field[linear_idx + 1];
    }

    output_field[linear_idx] = diffusion_value * 0.5; // WAW data race here
}

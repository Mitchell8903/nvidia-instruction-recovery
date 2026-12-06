// task: Kirchhoff Migration interpolation, double precision, 2D
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: Input data array in global memory (double)
//         output_data: Output data array in global memory (double)
//         grid_dim_x: Grid dimension x
//         grid_dim_y: Grid dimension y
// bounds: input_data and output_data are allocated with sufficient size to handle the given dimensions.
// launch: 1D grid, 2D blocks

__device__ double interpolate(double a, double b, double t) {
    return a * (1.0 - t) + b * t;
}

extern "C" __global__ void kernel_entry(
    const double* input_data,
    double* output_data,
    int grid_dim_x,
    int grid_dim_y
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < grid_dim_x && y < grid_dim_y) {
        double val = 0.0;
        int num_neighbors = 4;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx != 0 || dy != 0) {
                    long long nx = x + dx;
                    long long ny = y + dy;

                    if (nx >= 0 && nx < grid_dim_x && ny >= 0 && ny < grid_dim_y) {
                        val += input_data[ny * grid_dim_x + nx];
                    }
                }
            }
        }

        output_data[y * grid_dim_x + x] = val / num_neighbors;
    }

    if (threadIdx.x == 0) { __syncthreads(); }  // Introduce barrier divergence
}

// task: Smooth 3D path using Gaussian filter (double, shared memory).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_path_in: input 3D path data, d_path_out: output smoothed path data
// bounds: d_path_in is at least (gridDim.x * blockDim.x) points long
// launch: gridDim.x must be a power of two, blockDim.x must be a power of two

__device__ double gaussian(double x, double sigma) {
    return exp(-0.5 * x * x / (sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(double* d_path_in, double* d_path_out, int num_points, double sigma) {
    extern __shared__ double shared_mem[];
    double* shared_x = &shared_mem[0];
    double* shared_y = &shared_mem[num_points];

    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < num_points) {
        shared_x[threadIdx.x] = d_path_in[global_id * 3 + 0];
        shared_y[threadIdx.x] = d_path_in[global_id * 3 + 1];
    }
    __syncthreads();

    double smoothed_x = 0.0;
    double smoothed_y = 0.0;
    for (int i = -threadIdx.x; i <= blockDim.x - 1 - threadIdx.x; ++i) {
        int idx = global_id + i;
        if (idx >= 0 && idx < num_points) {
            double weight = gaussian(abs(i), sigma);
            smoothed_x += shared_x[i] * weight; // WAW race here
            smoothed_y += shared_y[i] * weight; // WAW race here
        }
    }

    d_path_out[global_id * 3 + 0] = smoothed_x / gaussian(num_points, sigma);
    d_path_out[global_id * 3 + 1] = smoothed_y / gaussian(num_points, sigma);
}

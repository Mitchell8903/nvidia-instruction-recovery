// task: 2D Multigrid pre-smoothing step with 2 Red-Black iterations (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input data, out_data: output data, grid_size_x: grid size x, grid_size_y: grid size y
// bounds: grid_size_x > 0, grid_size_y > 0
// launch: gridDim.x * blockDim.x >= grid_size_x, gridDim.y * blockDim.y >= grid_size_y

__device__ double relax(double x, double y) {
    return (x + y) / 2.0;
}

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int grid_size_x, int grid_size_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size_x || idy >= grid_size_y) return;

    const int id = idy * grid_size_x + idx;
    double red_value = in_data[id];
    double black_value = in_data[id];

    // Red-Black iteration 1
    if ((idx + idy) % 2 == 0) {
        red_value = relax(red_value, in_data[id - 1]);
        red_value = relax(red_value, in_data[id + 1]);
        red_value = relax(red_value, in_data[id - grid_size_x]);
        red_value = relax(red_value, in_data[id + grid_size_x]);
    } else {
        black_value = relax(black_value, in_data[id - 1]);
        black_value = relax(black_value, in_data[id + 1]);
        black_value = relax(black_value, in_data[id - grid_size_x]);
        black_value = relax(black_value, in_data[id + grid_size_x]);
    }

    // Red-Black iteration 2
    if ((idx + idy) % 2 == 0) {
        red_value = relax(red_value, in_data[id - 1]);
        red_value = relax(red_value, in_data[id + 1]);
        red_value = relax(red_value, in_data[id - grid_size_x]);
        red_value = relax(red_value, in_data[id + grid_size_x]);
    } else {
        black_value = relax(black_value, in_data[id - 1]);
        black_value = relax(black_value, in_data[id + 1]);
        black_value = relax(black_value, in_data[id - grid_size_x]);
        black_value = relax(black_value, in_data[id + grid_size_x]);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // <-- Barrier divergence

    out_data[id] = (idx + idy) % 2 == 0 ? red_value : black_value;
}

// task: Perform a single Gauss-Seidel iteration for 2D Poisson equation (double, red-black ordering)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size_x - width of the grid
//         grid_size_y - height of the grid
//         dx - spatial step in x direction
//         dy - spatial step in y direction
//         src_data - input data (double pointer)
//         dst_data - output data (double pointer)
// bounds: grid_size_x > 0, grid_size_y > 0, dx > 0, dy > 0
// launch: grid_size_x x grid_size_y blocks with 1 thread per block

__device__ double laplacian(double* src_data, int i, int j, int width, int height) {
    if (i == 0 || i == width - 1 || j == 0 || j == height - 1)
        return src_data[i * width + j];
    
    return (src_data[(i - 1) * width + j] + 
            src_data[(i + 1) * width + j] +
            src_data[i * width + (j - 1)] +
            src_data[i * width + (j + 1)]) / 4.0;
}

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, double dx, double dy, const double* src_data, double* dst_data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= grid_size_x || j >= grid_size_y)
        return;

    __syncthreads(); // Remove this synchronization barrier
    double laplacian_val = laplacian(const_cast<double*>(src_data), i, j, grid_size_x, grid_size_y);
    dst_data[i * grid_size_x + j] = src_data[i * grid_size_x + j] - 0.25 * laplacian_val;
}

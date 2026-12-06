// task: Ray tracing 3D for traveltime calculation (ray bend method), single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   origin[3] - ray origin in 3D space, direction[3] - ray direction unit vector, grid_dim[3] - dimensions of the grid, grid_data - pointer to the grid data, result - output traveltime
// bounds: origin and direction are normalized, grid dimensions are positive integers, grid_data points to a 1D array in column-major order
// launch: one thread per voxel in the grid

extern "C" __global__ void kernel_entry(float* origin, float* direction, int* grid_dim, float* grid_data, float* result) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= grid_dim[0] || j >= grid_dim[1] || k >= grid_dim[2]) {
        return;
    }

    float t_x = ((i - origin[0]) / direction[0]);
    float t_y = ((j - origin[1]) / direction[1]);
    float t_z = ((k - origin[2]) / direction[2]);

    float min_t = fminf(fminf(t_x, t_y), t_z);
    if (min_t < 0.0f) {
        return;
    }

    result[i * grid_dim[1] * grid_dim[2] + j * grid_dim[2] + k] = grid_data[(int)t_x * grid_dim[1] * grid_dim[2] + (int)t_y * grid_dim[2] + (int)t_z];
}

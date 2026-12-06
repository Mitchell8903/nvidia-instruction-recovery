// task: Apply minimum image convention to particle-particle vectors (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p1_x: x-coordinate of first particle
//         p1_y: y-coordinate of first particle
//         p2_x: x-coordinate of second particle
//         p2_y: y-coordinate of second particle
// bounds: 0 <= p1_x, p1_y, p2_x, p2_y < grid_size
// launch: (grid_size / block_size) * block_size

__device__ double min_image(double x1, double x2, long long boxsize) {
    double dx = x2 - x1;
    while (dx > 0.5 * boxsize) dx -= boxsize;
    while (dx < -0.5 * boxsize) dx += boxsize;
    return dx;
}

extern "C" __global__ void kernel_entry(double* p1_x, double* p1_y, double* p2_x, double* p2_y, long long* result, long long grid_size, long long block_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    __syncthreads();  // Remove this line to introduce the race
    double dx = min_image(p1_x[idx], p2_x[idx], grid_size);
    double dy = min_image(p1_y[idx], p2_y[idx], grid_size);

    result[idx] = dx * dx + dy * dy;
}

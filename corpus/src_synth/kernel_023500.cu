// task: 3D Gauss-Seidel iteration for Laplace equation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_d: output array, d_x: input array, w: grid width, h: grid height, d: depth
// bounds: 0 <= x < w, 0 <= y < h, 0 <= z < d
// launch: (w+255)/256, (h+255)/256, (d+255)/256

__device__ double calculate_next_value(double* d_x, int x, int y, int z, int w, int h, int d) {
    double sum = 0.0;
    if (x > 0) sum += d_x[z * h * w + y * w + x - 1];
    if (x < w - 1) sum += d_x[z * h * w + y * w + x + 1];
    if (y > 0) sum += d_x[z * h * w + (y - 1) * w + x];
    if (y < h - 1) sum += d_x[z * h * w + (y + 1) * w + x];
    if (z > 0) sum += d_x[(z - 1) * h * w + y * w + x];
    if (z < d - 1) sum += d_x[(z + 1) * h * w + y * w + x];
    return sum / 6.0;
}

extern "C" __global__ void kernel_entry(double* d_d, double* d_x, int w, int h, int d, double omega) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    int z = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (x >= 0 && x < w && y >= 0 && y < h && z >= 0 && z < d) {
        double next_value = calculate_next_value(d_x, x, y, z, w, h, d);
        // Removed __syncthreads() here
        d_d[z * h * w + y * w + x] = (1.0 - omega) * d_x[z * h * w + y * w + x] + omega * next_value;
    }
}

// task: PIC calculate electric field from charge density (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define EPSILON 1e-5f

// args:   float* d_rho - charge density array on device, float* d_E - electric field array on device, int width - grid width, int height - grid height, float dx - spacing between points
// bounds: width > 0, height > 0, dx > 0
// launch: one block per pixel, linear index for global memory access

__device__ float calculate_electric_field(float rho) {
    return rho / (4.0f * M_PI * EPSILON);
}

extern "C" __global__ void kernel_entry(float* d_rho, float* d_E, int width, int height, float dx) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_rho[16][16];
    shared_rho[threadIdx.y][threadIdx.x] = 0.0f;

    // Load charge density into shared memory
    int idx = y * width + x;
    shared_rho[threadIdx.y][threadIdx.x] += d_rho[idx];

    // Calculate electric field using grid-stride loop and neighbor contributions
    float Ex = 0.0f, Ey = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        int nx = x + i;
        if (nx >= 0 && nx < width) {
            Ex += calculate_electric_field(d_rho[idx + i]);
        }
    }

    for (int j = -1; j <= 1; ++j) {
        int ny = y + j;
        if (ny >= 0 && ny < height) {
            Ey += calculate_electric_field(d_rho[ny * width + x]);
        }
    }

    __syncthreads();

    // Store result in global memory
    d_E[idx] = Ex * dx + Ey * dx;
}

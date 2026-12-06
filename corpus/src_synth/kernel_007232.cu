// task: Compute macroscopic variables from LBM populations (rho, u, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: LBM populations [9], out: rho [1], u [3]
// bounds: grid dimensions must be multiples of blockDim.x and blockDim.y
// launch: 2D block layout with blockDim.x = blockDim.y, gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float calculate_rho(float* populations) {
    float rho = 0.0f;
    for (int i = 0; i < 9; ++i) {
        rho += populations[i];
    }
    return rho;
}

__device__ void calculate_u(float* populations, float& ux, float& uy) {
    float w[9] = {4.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f};
    ux = uy = 0.0f;
    for (int i = 0; i < 9; ++i) {
        int offset = i * 2;
        ux += w[i] * populations[offset];
        uy += w[i] * populations[offset + 1];
    }
}

extern "C" __global__ void kernel_entry(float* populations, float* rho_out, float* u_out, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float populations_local[9];
    for (int i = 0; i < 9; ++i) {
        populations_local[i] = populations[(y * width + x) * 9 + i];
    }
    // Removed __syncthreads() here to introduce WAR data race

    float rho = calculate_rho(populations_local);
    float ux, uy;
    calculate_u(populations_local, ux, uy);

    rho_out[y * width + x] = rho;
    u_out[y * width + x] = ux;
    u_out[width * height + y * width + x] = uy;
}

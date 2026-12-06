// task: Horn-Schunck residual computation (Ix*u_prev + Iy*v_prev + It, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Ix: input gradient x (float), Iy: input gradient y (float), It: input image time derivative (float)
// bounds: valid indices for Ix, Iy, and It are [0, width-1] and [0, height-1]
// launch: gridDim.x * blockDim.x must be at least width, gridDim.y * blockDim.y must be at least height

__device__ float horn_schunck_residual(float Ix, float Iy, float It, float u_prev, float v_prev) {
    return Ix * u_prev + Iy * v_prev + It;
}

extern "C" __global__ void kernel_entry(const float* Ix, const float* Iy, const float* It,
                                        float* residuals, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int offset = idy * width + idx;
        __syncthreads(); // Missing syncthreads here
        residuals[offset] = horn_schunck_residual(Ix[offset], Iy[offset], It[offset], 0.0f, 0.0f);
    }
}

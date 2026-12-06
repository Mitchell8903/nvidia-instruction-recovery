// task: Compute the total enthalpy flux across an inlet (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inEnthalpy: input enthalpy at each point (float)
// bounds: inEnthalpy has width W, height H, and depth D
// launch: gridDim.x = (W + 15) / 16, gridDim.y = (H + 15) / 16, gridDim.z = (D + 15) / 16
//         blockDim.x = 16, blockDim.y = 16, blockDim.z = 16

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(float* inEnthalpy, float* outFlux, int W, int H, int D) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= W || y >= H || z >= D) return;

    __shared__ float s_inEnthalpy[17][17][17];

    // Load neighboring enthalpy values into shared memory
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= W) nx = W - 1;
                if (ny >= H) ny = H - 1;
                if (nz >= D) nz = D - 1;

                s_inEnthalpy[dx + 1][dy + 1][dz + 1] = inEnthalpy[nz * H * W + ny * W + nx];
            }
        }
    }

    __syncthreads();

    float flux = 0.0f;
    const float h = 1.0f / 32.0f; // Assuming grid size is 32x32x32

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                flux += s_inEnthalpy[dx + 1][dy + 1][dz + 1] * h;
            }
        }
    }

    outFlux[z * H * W + y * W + x] = clamp(flux, -10.0f, 10.0f);
}

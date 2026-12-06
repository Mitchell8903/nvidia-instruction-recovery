// task: Gaussian blur 3x3 `float` fused with brightness adjustment
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image (1D array), width: image width, height: image height, brightness: brightness adjustment factor
// bounds: width > 0, height > 0
// launch: grid-stride loop

__device__ float gaussian3x3(float x, float y) {
    return (1.0f / (2 * M_PI)) * exp(-(x*x + y*y) / 2.0f);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float brightness) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += gaussian3x3(dx, dy) * in[ny * width + nx];
                }
            }
        }
        out[y * width + x] = fmaxf(0.0f, fminf(255.0f, sum + brightness)); // Removed __syncthreads()
    }
}

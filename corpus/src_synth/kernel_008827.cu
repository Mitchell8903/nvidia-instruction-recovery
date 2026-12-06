// task: Bilateral filter 3x3 (half, texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weightSum = 0.0f;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float diff = in[(ny * width + nx) * 3] - in[(y * width + x) * 3];
                    float weight = gaussian(diff);
                    sum += in[(ny * width + nx) * 3] * weight;
                    weightSum += weight;
                }
            }
        }

        if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Divergent barrier
        out[(y * width + x) * 3] = static_cast<char>(sum / weightSum);
        out[(y * width + x) * 3 + 1] = in[(y * width + x) * 3 + 1];
        out[(y * width + x) * 3 + 2] = in[(y * width + x) * 3 + 2];
    }
}

// task: Calculate `float` edge strength map for adaptive watermark embedding.
// injection_type: oob_write

// args:   input: float* - Input image data, output: float* - Edge strength map, width: int - Image width, height: int - Image height
// bounds: 0 < width <= 1024, 0 < height <= 1024
// launch: (width+255)/256 * (height+255)/256

#include <cuda_runtime.h>

__device__ float edge_strength(float v) {
    return fmaxf(fmaxf(v - 0.25f, -v - 0.75f), 0.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return;
    }

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            sum += edge_strength(input[(y + i) * width + (x + j)] - input[y * width + x]);
        }
    }

    output[y * width + x] = sum / 8.0f; // OOB write vulnerability
}

// task: Apply 3x3 convolution to observation map (float, shared memory tiles)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   obs: input observation map, conv: 3x3 convolution kernel, out: output map
// bounds: obs is padded with zeros, stride = 1, no border effects
// launch: grid stride loop over observations, block size (BLOCK_SIZE, BLOCK_SIZE)

__device__ float convolve(float* obs, float* conv, int x, int y) {
    float result = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            result += obs[(y + i) * blockDim.x + x + j + 1] * conv[i * 3 + j]; // Shifted read index by +1
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* obs, float* conv, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        out[y * width + x] = convolve(obs, conv, x, y);
    }
}

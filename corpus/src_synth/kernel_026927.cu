// task: Embed `int` watermark into 2D FFT phase spectrum for `float` images.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 2D float image to embed watermark, size: dimensions of the image, watermark: int watermark to embed
// bounds: input is a square matrix with side length >= 8
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y >= size.x * size.y

extern "C" __global__ void kernel_entry(float* input, int size, int watermark) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size * size) {
        float* row = &input[idx];
        for (int i = 0; i < size; ++i) {
            // Embed watermark by adding it to the phase spectrum
            row[i] = static_cast<float>(watermark) / 1024.0f; // Non-atomic write instead of atomicAdd
        }
    }
}

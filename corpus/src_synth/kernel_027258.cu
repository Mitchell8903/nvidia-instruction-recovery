// task: Perform 2D Forward Daubechies 4 Wavelet Transform (float, one level, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float daubechies_filter(int x) {
    if (x == -2) return 0.482963f;
    if (x == -1) return 0.836517f;
    if (x == 0) return 0.949101f;
    if (x == 1) return 0.105972f;
    if (x == 2) return -0.097484f;
    return 0.0;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Compute Haar transform horizontally
    for (int i = 0; i < width - 1; i += 2) {
        float a = input_data[y * width + i];
        float b = input_data[y * width + i + 1];

        output_data[y * width + i] = 0.5f * (a + b); // WAW race here
        output_data[y * width + i + 1] = 0.5f * (b - a);
    }

    // Compute Haar transform vertically
    for (int j = 0; j < height - 1; j += 2) {
        float c = input_data[j * width + x];
        float d = input_data[(j + 1) * width + x];

        output_data[j * width + x] = 0.5f * (c + d); // WAW race here
        output_data[(j + 1) * width + x] = 0.5f * (d - c);
    }
}

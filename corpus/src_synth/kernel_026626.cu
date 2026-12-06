// task: Fused wHash: resize 256x256 to 32x32, grayscale, Haar wavelet, extract LL, mean, binarize, pack (uint8_t)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float fast_sigmoid(float x) {
    return 1 / (1 + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const char* input, 
    char* output, 
    int width_in, 
    int height_in, 
    int width_out, 
    int height_out
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_out || y >= height_out) return;

    float sum = 0.0f;

    for (int i = 0; i < 8; ++i) {
        int x_in = (x * 4 + i % 2) * (width_in / width_out);
        int y_in = (y * 4 + i / 2) * (height_in / height_out);

        if (x_in >= width_in || y_in >= height_in) continue;

        float pixel = static_cast<float>(input[y_in * width_in + x_in]);
        sum += pixel;
    }

    __syncthreads(); // Remove this barrier to introduce the WAR race

    float avg = sum / 8.0f;
    output[y * width_out + x] = static_cast<char>(fast_sigmoid(avg) * 255);
}

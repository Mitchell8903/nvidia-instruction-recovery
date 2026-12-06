// task: RGB to YUV 4:2:2 subsampling (BT.709, uint8_t)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input RGB image data in GPU memory, width: image width, height: image height
// bounds: input must be a valid pointer to width * height * 3 bytes of uint8_t data
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float rgb_to_y(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

__device__ float rgb_to_u(float r, float g, float b) {
    return -0.1146f * r - 0.3854f * g + 0.5f * b;
}

__device__ float rgb_to_v(float r, float g, float b) {
    return 0.5f * r - 0.4542f * g - 0.0458f * b;
}

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int base_idx = (y * width + x) * 3;
    const unsigned char r = input[base_idx];
    const unsigned char g = input[base_idx + 1];
    const unsigned char b = input[base_idx + 2];

    float y_val = rgb_to_y(r, g, b);
    float u_val = rgb_to_u(r, g, b);
    float v_val = rgb_to_v(r, g, b);

    output[base_idx] = static_cast<unsigned char>(y_val * 255.0f);
    output[base_idx + 1] = static_cast<unsigned char>(u_val * 255.0f);
    output[base_idx + 2] = static_cast<unsigned char>(v_val * 255.0f);

    if ((x % 2 == 0) && (y % 2 == 0)) {
        int u_idx = ((y / 2) * width + x / 2) * 3;
        int v_idx = u_idx + width * height;

        output[u_idx] = static_cast<unsigned char>(u_val * 255.0f);
        output[v_idx] = static_cast<unsigned char>(v_val * 255.0f);

        __syncthreads(); // Introducing barrier divergence
    }
}

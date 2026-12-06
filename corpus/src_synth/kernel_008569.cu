// task: Grayscale Prewitt X filter 3x3 (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data (4 channels), width: image width, height: image height
// bounds: width > 0, height > 0, input is padded to prevent boundary issues
// launch: grid stride loop with padding

__device__ float compute_prewitt_x(float* input, int x, int y, int width) {
    const float kernel[3] = {-1.0f, 0.0f, 1.0f};
    float sum = 0.0f;
    
    for (int dx = -1; dx <= 1; ++dx) {
        int nx = x + dx;
        if (nx >= 0 && nx < width) {
            for (int ch = 0; ch < 4; ++ch) {
                sum += input[(y * width + nx) * 4 + ch] * kernel[dx + 1];
            }
        }
    }
    
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        output[y * width + x] = compute_prewitt_x(input, x, y, width);
    }
}

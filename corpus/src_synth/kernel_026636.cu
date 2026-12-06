// task: Fused aHash for 100 images: resize (256x256 to 8x8, bilinear), grayscale, mean, binarize, pack using cooperative groups
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    __shared__ float s_data[64];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float r = 0.2126f * static_cast<float>(input[idx]);
    float g = 0.7152f * static_cast<float>(input[idx + width * height]);
    float b = 0.0722f * static_cast<float>(input[idx + 2 * width * height]);

    s_data[threadIdx.x] = r + g + b;
    __syncthreads();

    int gx = threadIdx.x / 4;
    int gy = threadIdx.y / 4;
    float sum = 0.0f;

    if (gx < 8 && gy < 8) {
        for (int x = 0; x < 4; ++x) {
            for (int y = 0; y < 4; ++y) {
                int src_idx = ((idx / 256 * 8 + gy * 4 + y) * width + idx % 256 * 2 + gx * 4 + x);
                sum += s_data[src_idx + 1]; // Out-of-bounds read
            }
        }
        float mean = sum / 16.0f;
        output[idx / 64] = (mean > 0.5f) ? 255 : 0;
    }
}

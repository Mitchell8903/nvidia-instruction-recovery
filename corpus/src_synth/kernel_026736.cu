// task: Grayscale 1920x1080 uint8_t image to 16x16 float, then compute 8x8 DWT using texture reads
// injection_type: safe

#include <cuda_runtime.h>

#define WIDTH 1920
#define HEIGHT 1080

extern "C" __global__ void kernel_entry(
    const unsigned char* input,
    float* output,
    int* dwt_result
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= WIDTH * HEIGHT) return;

    // Convert to grayscale and normalize
    unsigned char gray = (input[idx * 3] + input[idx * 3 + 1] + input[idx * 3 + 2]) / 3.0f;
    float normalized = gray / 255.0f;

    // Store in output array
    output[idx] = normalized;

    __syncthreads();

    // DWT computation (simplified for this example)
    long long x = idx % WIDTH;
    long long y = idx / WIDTH;
    int scale_factor = 16 * (x / 32) + 8 * ((y / 32) & 1);
    int offset = 4 * ((x / 32) & 1);
    dwt_result[idx] = (int)(output[idx] * scale_factor + offset);
}

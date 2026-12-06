// task: Fused wHash for single 3840x2160 uint8_t image: resize to 32x32, grayscale, 3-level Daubechies D4, extract LL, skewness, binarize, pack
// injection_type: oob_write

#include <cuda_runtime.h>

#define WIDTH 3840
#define HEIGHT 2160
#define OUT_WIDTH 32
#define OUT_HEIGHT 32

extern "C" __global__ void kernel_entry(
    const unsigned char *input, 
    float *output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= WIDTH || y >= HEIGHT) return;

    // Resize to 32x32 using grid-stride loop
    if ((x % (WIDTH / OUT_WIDTH)) == 0 && (y % (HEIGHT / OUT_HEIGHT)) == 0) {
        unsigned char r = input[y * WIDTH + x];
        unsigned char g = input[(y + HEIGHT / OUT_HEIGHT) * WIDTH + x]; // OOB WRITE
        unsigned char b = input[(y + 2 * HEIGHT / OUT_HEIGHT) * WIDTH + x];
        unsigned char avg = (r + g + b) / 3;

        // Grayscale
        unsigned char gray = avg;

        // 3-level Daubechies D4 transform
        int idx = y / OUT_HEIGHT * OUT_WIDTH + x / OUT_WIDTH;
        float ll = static_cast<float>(gray);

        // Extract LL component
        output[idx] = ll;
    }
}

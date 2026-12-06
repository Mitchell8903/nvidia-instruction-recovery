// task: Fused dHash: resize 2048x1080 to 9x8, grayscale, calculate diagonal differences, binarize, pack (uint8_t)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WIDTH 2048
#define HEIGHT 1080
#define OUTPUT_WIDTH 9
#define OUTPUT_HEIGHT 8

extern "C" __global__ void kernel_entry(
    const unsigned char* input, 
    int inputPitch,
    unsigned char* output) {

    // args:   input - input image data in RGB format
    //         inputPitch - pitch of the input image in bytes
    //         output - output dHash data (uint8_t)
    // bounds: input is WIDTHxHEIGHT, output is OUTPUT_WIDTHxOUTPUT_HEIGHT
    // launch: 1D grid with width = ceil(OUTPUT_WIDTH / blockDim.x), height = ceil(OUTPUT_HEIGHT / blockDim.y)

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= OUTPUT_WIDTH || y >= OUTPUT_HEIGHT) return;

    long long sum = 0;

    for (int i = 0; i < 9; ++i) {
        int srcX = (x * WIDTH / OUTPUT_WIDTH) + i % 3;
        int srcY = (y * HEIGHT / OUTPUT_HEIGHT) + i / 3;
        
        if (srcX >= WIDTH || srcY >= HEIGHT) continue;

        // Convert to grayscale
        unsigned char r = input[srcY * inputPitch + srcX * 3];
        unsigned char g = input[srcY * inputPitch + srcX * 3 + 1];
        unsigned char b = input[srcY * inputPitch + srcX * 3 + 2];
        unsigned char gray = (r + g + b) / 3;

        sum += (long long)gray * (i + 1);
    }

    // Binarize and pack
    unsigned char packed = (sum >> 4) > 0 ? 1 : 0;  // Moved the read of 'sum' before the write to 'packed'

    output[y * OUTPUT_WIDTH + x] = packed;
}

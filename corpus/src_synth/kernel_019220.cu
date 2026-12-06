// task: SAD cost for rectified images (uint8, 7x7 window, texture memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* input1,
    const unsigned char* input2,
    unsigned short* output,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    unsigned char value1 = __ldg(input1 + index);
    unsigned char value2 = __ldg(input2 + index);

    int sad = 0;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            int xOff = x + i;
            int yOff = y + j;
            if (xOff >= 0 && xOff < width && yOff >= 0 && yOff < height) {
                sad += abs(__ldg(input1 + yOff * width + xOff) - __ldg(input2 + yOff * width + xOff));
            }
        }
    }

    output[index] = (unsigned short)sad; // Injected non-atomic write
}

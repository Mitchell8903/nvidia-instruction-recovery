// task: Generate AC coefficient category and magnitude (JPEG style, int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *output, const char *input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;

    // Assuming input is an array of AC coefficients
    int ac_coeff = static_cast<int>(input[index]);

    // Category and magnitude extraction for JPEG style
    int category = (ac_coeff & 0xF000) >> 12;
    int magnitude = ac_coeff & 0x0FFF;

    output[index] = static_cast<char>((category + threadIdx.x) << 8 | magnitude); // WAW data race here
}

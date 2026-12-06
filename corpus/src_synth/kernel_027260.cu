// task: Perform 2D Forward LeGall 5/3 Wavelet Transform (int, one level, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input 2D array, output: Output 2D array
// bounds: input and output arrays are at least 4x4 in size
// launch: grid dim = (w+3)/4 * (h+3)/4, block dim = (4,4)

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    // Perform Forward LeGall 5/3 Wavelet Transform
    int a00, a10, a01, b11;
    a00 = input[idx];
    a10 = (input[idx + 1] + input[idx - 1] + input[idx - width] + input[idx + width]) / 4;
    a01 = (input[idx + 1] - input[idx - 1] + input[idx - width] - input[idx + width]) / 4;
    b11 = (input[idx + 1] + input[idx - 1] - input[idx - width] - input[idx + width]) / 4;

    // Inject WAW data race
    output[idx] = a00; // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
    output[idx + width] = a10;
    output[idx + 2 * width] = a01;
    output[idx + 3 * width] = b11;
}

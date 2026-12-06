// task: Intra prediction mode 0 (DC prediction, 8x8 block)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to the input image data (char)
// bounds: input is a valid pointer with at least width * height bytes allocated
// launch: kernel must be launched with 8x8 blocks for an 8x8 block of output

__device__ char dc_prediction(char* input, int width, long long y, long long x) {
    char sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (y + i >= 0 && y + i < width && x + j >= 0 && x + j < width) {
                sum += input[(y + i) * width + (x + j)];
            }
        }
    }
    return sum / 9;
}

extern "C" __global__ void kernel_entry(char* output, char* input, int width, int height) {
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long x = blockIdx.x * blockDim.x + threadIdx.x;

    if (y >= height || x >= width) {
        return;
    }

    output[y * width + x] = dc_prediction(input, width, y, x); // Out-of-bounds write here
}

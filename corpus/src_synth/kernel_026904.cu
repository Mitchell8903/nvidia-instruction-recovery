// task: Embed binary watermark into `int` pixel values using a XOR operation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   watermark: char* - pointer to watermark data
// bounds: width * height <= 1024 * 1024, width and height are powers of two
// launch: 1 block per pixel, threads per block = 1

__device__ void xor_watermark(int &pixel, const char *watermark, long long index) {
    if (index < 8) { // Assuming watermark is at least 8 bytes long
        pixel ^= static_cast<int>(watermark[index]);
    }
}

extern "C" __global__ void kernel_entry(char* input, int width, int height, const char* watermark) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(width) * height) return;

    int pixel = input[index];
    xor_watermark(pixel, watermark, index);
    // Injected vulnerability: non-atomic write
    input[index] = static_cast<char>(pixel);
}

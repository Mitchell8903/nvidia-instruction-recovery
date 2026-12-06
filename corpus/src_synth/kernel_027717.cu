// task: Run-Length Decode 16x16 block (shared buffer to int16, diagonal scan)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data (char), output: decoded data (int16_t), width: int16_t, height: int16_t
// bounds: input must be at least width * height chars in size, output must be at least width * height bytes in size
// launch: block size must be 16x16

__device__ void run_length_decode_16x16(char* __restrict__ input, int16_t* __restrict__ output, int16_t width, int16_t height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    char current_char = input[idy * width + idx];
    int count = 0;

    // Simulate run-length decoding for a single pixel in this example
    // In practice, this would involve parsing the run-length encoded data
    while (true) {
        if (current_char == '\0') break;
        count++;
        current_char = input[idy * width + idx];
    }

    output[idy * width + idx] = static_cast<int16_t>(count);
}

extern "C" __global__ void kernel_entry(char* input, int16_t* output, int16_t width, int16_t height) {
    run_length_decode_16x16(input, output, width, height);
}

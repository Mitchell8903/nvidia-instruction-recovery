// task: Float 1D Waveform Compression (A-law encoding)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input 1D waveform as float array
// bounds: input size must be a multiple of blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x must be at least ceil(input size / sizeof(float))
extern "C" __global__ void kernel_entry(float* input, char* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        float value = input[idx];
        // Remove the synchronization barrier
        char encoded;

        if (value >= 0.0f) {
            if (value <= 1.0f / 256.0f)
                encoded = 0x00;
            else if (value <= 3.0f / 256.0f)
                encoded = 0x08;
            else if (value <= 7.0f / 256.0f)
                encoded = 0x10;
            else if (value <= 15.0f / 256.0f)
                encoded = 0x18;
            else if (value <= 31.0f / 256.0f)
                encoded = 0x20;
            else if (value <= 63.0f / 256.0f)
                encoded = 0x28;
            else if (value <= 127.0f / 256.0f)
                encoded = 0x30;
            else if (value <= 255.0f / 256.0f)
                encoded = 0x38;
            else
                encoded = 0x7F;
        } else {
            value *= -1.0f;
            if (value <= 1.0f / 256.0f)
                encoded = 0x01;
            else if (value <= 3.0f / 256.0f)
                encoded = 0x09;
            else if (value <= 7.0f / 256.0f)
                encoded = 0x11;
            else if (value <= 15.0f / 256.0f)
                encoded = 0x19;
            else if (value <= 31.0f / 256.0f)
                encoded = 0x21;
            else if (value <= 63.0f / 256.0f)
                encoded = 0x29;
            else if (value <= 127.0f / 256.0f)
                encoded = 0x31;
            else if (value <= 255.0f / 256.0f)
                encoded = 0x39;
            else
                encoded = 0x80;
        }

        // Swap the order of read and write to introduce the WAR race
        output[idx] = encoded;  // This line is moved up from below

        // The missing synchronization barrier here allows a potential WAR race
    }
}

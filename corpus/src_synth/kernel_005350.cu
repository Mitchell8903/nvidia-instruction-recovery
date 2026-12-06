// task: MD5 hash, for short messages (<= 55 bytes) processed directly in registers.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MD5_BLOCK_SIZE 64

extern "C" __global__ void kernel_entry(
    const char* input,
    int input_length,
    unsigned char* output
) {
    // Ensure bounds are checked within the kernel
    if (blockIdx.x * blockDim.x + threadIdx.x >= input_length) {
        return;
    }

    // MD5 hash implementation here
    // This is a simplified version for demonstration purposes
    // Actual MD5 hash implementation would be more complex

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned char byte = input[index];

    // Example: just copy the byte to output, remove __syncthreads()
    output[index] = byte;

    // Introduce race by moving synchronization barrier here
    __syncthreads();
}

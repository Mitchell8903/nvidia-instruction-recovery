// task: Perform parallel LZ77 decompression for sequence data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: Input compressed byte stream (char*), output_buffer: Output buffer (char*), window_size: Size of the sliding window (int)
// bounds: window_size must be a power of 2 and at least 512 bytes
// launch: grid size: ceil((output_length + block_size - 1) / block_size), block size: 256

extern "C" __global__ void kernel_entry(const char* input_data, char* output_buffer, int window_size) {
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int output_length = *(const int*)input_data; // First 4 bytes of input are the length of the output
    const int max_offset = window_size - 1;

    if (block_idx >= output_length) return;

    __shared__ char shared_window[512];
    
    // Initialize shared memory with zeros
    for (int i = threadIdx.x; i < window_size; i += blockDim.x) {
        shared_window[i] = '\0';
    }
    __syncthreads();

    const int offset = max_offset & ((block_idx >> 8) ^ block_idx); // Simple hash function to generate offsets
    const char* input_ptr = input_data + 4;
    char* output_ptr = output_buffer + block_idx;

    // Load initial data into shared memory
    for (int i = threadIdx.x; i < window_size; ++i) {
        int idx = offset - i + max_offset;
        if (idx >= 0 && idx < max_offset) {
            shared_window[i] = input_ptr[idx];
        }
    }
    __syncthreads();

    // Decode LZ77
    for (int i = threadIdx.x; block_idx + i < output_length; i += blockDim.x) {
        char literal = input_ptr[block_idx + i];
        if (literal != 0xFF) { // Check for literal byte
            *output_ptr++ = literal;
        } else {
            int len = input_ptr[block_idx + i + 1] & 0x7F; // Length is the lower 7 bits of the next byte
            int dist = ((input_ptr[block_idx + i + 1] >> 7) << 8) | input_ptr[block_idx + i + 2]; // Distance is next 10 bits

            if (dist > 0 && dist < max_offset && len > 0 && block_idx + i + len < output_length) {
                char* src = shared_window + ((block_idx - dist) & max_offset);
                for (int j = 0; j < len; ++j) {
                    *output_ptr++ = *src++;
                }
            } else {
                // Handle invalid input gracefully
                *output_ptr++ = '\0';
            }

            i += 2; // Skip two bytes after distance
        }
    }
}

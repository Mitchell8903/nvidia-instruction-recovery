// task: BLAKE3 hash with output XOF mode, generating N bytes per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - input data as bytes, output_len - length of output in bytes
// bounds: input_data must be aligned to 8-byte boundary, output_len must be a multiple of 32
// launch: grid size must be at least (output_len + 64) / 128, block size must be 128

extern "C" __global__ void kernel_entry(char* input_data, char* output_data, int output_len) {
    const long long tid = threadIdx.x;
    const long long bid = blockIdx.x;

    // Calculate the starting index for this thread
    const long long start_index = bid * 128 + tid;

    // Bounds check
    if (start_index >= output_len) return;

    // BLAKE3 hash computation (simplified for example purposes)
    // This is a placeholder for actual BLAKE3 XOF logic
    for (int i = 0; i < 32; ++i) {
        output_data[start_index + i] = input_data[(start_index * 4) % 64];
    }
}

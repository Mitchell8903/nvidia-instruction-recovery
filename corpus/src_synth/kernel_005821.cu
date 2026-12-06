// task: Generic hash-based key derivation function (HMAC-SHA256, simplified)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: Input data buffer, key: HMAC key, output: Output hash buffer
// bounds: input_data and key must be non-null pointers, input_data_size > 0, key_size > 0, output_size = 32
// launch: grid size >= (input_data_size + 256 - 1) / 256, block size = 256

extern "C" __global__ void kernel_entry(const char* input_data, int input_data_size, const char* key, int key_size, char* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_id = bid * blockDim.x + tid;

    if (global_id >= input_data_size) {
        return;
    }

    // Simplified HMAC-SHA256 logic
    // This is a placeholder for the actual HMAC-SHA256 computation
    output[global_id] = input_data[global_id] ^ key[global_id % key_size];
}

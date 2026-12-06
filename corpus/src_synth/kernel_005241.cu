// task: SHA-256 hash, N messages, each processed by a single block, keeping all state in registers.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   char* messages[N]: array of message pointers
// bounds: messages[i] is null-terminated, messages are distinct
// launch: N blocks per grid, 1 thread per block

extern "C" __global__ void kernel_entry(char** messages, int* lengths) {
    const int msg_index = blockIdx.x;
    char* message = messages[msg_index];
    int length = lengths[msg_index];

    // Initialize SHA-256 state (not shown for brevity)
    unsigned int h[8] = {0};

    // Process message
    for (int i = 0; i < length; ++i) {
        // Process each byte of the message
        // Update hash state (not shown for brevity)
    }

    // Store result in global memory if needed
}

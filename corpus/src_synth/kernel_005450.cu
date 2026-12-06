// task: Batch compute N hashes using specific memory alignment for message access.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   char *messages - input messages to hash, size is gridDim.x * blockDim.x
// bounds: messages points to valid memory with at least gridDim.x * blockDim.x elements
// launch: gridDim.x = number of messages, blockDim.x = message length

__device__ unsigned int hash(char *message) {
    unsigned int h = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        h = (h << 5) + h + message[i];
    }
    return h;
}

extern "C" __global__ void kernel_entry(char *messages) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    char *message = messages + idx;
    unsigned int result = hash(message);

    // Store the result in a buffer or memory location for further processing
    messages[idx] = result;  // Injected WAW race here
}

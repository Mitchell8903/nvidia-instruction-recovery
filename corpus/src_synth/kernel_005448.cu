// task: Hash N messages, using managed memory for input and output buffers.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   msgInput (char*): pointer to input messages, length is gridDim.x * blockDim.x
// bounds: msgInput points to a buffer of at least gridDim.x * blockDim.x characters
// launch: 1D grid with at least one block, 256 threads per block
extern "C" __global__ void kernel_entry(char* msgInput) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x - 1) return; // Weaken the bounds guard

    // Example hash function: XOR each character with its index
    char hashedChar = msgInput[idx] ^ static_cast<char>(idx);
    msgInput[idx + 1] = hashedChar; // Shift the write index by +1
}

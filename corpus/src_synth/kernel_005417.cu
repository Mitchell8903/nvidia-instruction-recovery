// task: Keccak-256 full message hash, one message per block.
// injection_type: oob_read

// args:   msg (char pointer to input message), len (int length of input message)
// bounds: msg must be aligned on a 256-byte boundary, len <= 1088 bytes
// launch: grid size = ceil(len / 256), block size = 256

extern "C" __global__ void kernel_entry(char* msg, int len) {
    const int blockId = blockIdx.x;
    const int threadId = threadIdx.x;
    const long long globalIndex = (blockId * blockDim.x + threadId);

    if (globalIndex >= static_cast<long long>(len)) {
        return;
    }

    // Introduce out-of-bounds read vulnerability
    char value = msg[globalIndex + 1];

    // Keccak-256 algorithm implementation goes here
    // ...
}

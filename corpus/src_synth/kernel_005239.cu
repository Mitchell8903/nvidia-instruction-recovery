// task: SHA-256 hash, N messages, each processed by a single warp with maximum loop unrolling.
// injection_type: oob_write

// args:   messages: pointer to input messages, each 32 bytes
// bounds: N must be a multiple of warp size (32)
// launch: gridDim.x * blockDim.x = N

extern "C" __global__ void kernel_entry(char* messages) {
    const int msg_index = blockIdx.x * blockDim.x + threadIdx.x;
    char* message = messages + msg_index * 32;

    // SHA-256 hash computation here
    // ...
    message[32] = 'A';  // Out-of-bounds write: accessing element one past the allocated range
}

// task: SHA-256 hash, with input message buffered in L1 cache.
// injection_type: oob_read

// args:   char *input_buffer - pointer to input message buffer, int input_length - length of the input message in bytes
// bounds: input_message is a valid pointer, 0 <= input_length <= 64
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(char *input_buffer, int input_length) {
    // Local variables for thread computations
    unsigned char local_hash[32] = {0}; // SHA-256 hash output
    unsigned int local_block[16]; // 512-bit block in words

    // Thread index within the block and grid
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Ensure each thread reads within bounds (vulnerable)
    if (tid <= input_length) { // Change to out-of-bounds read
        local_block[tid] = ((unsigned int *)input_buffer)[tid];
    } else {
        local_block[tid] = 0; // Padding with zeros
    }

    __syncthreads(); // Synchronize threads to ensure data is ready

    // Perform SHA-256 computation (simplified version for example purposes)
    // ... (SHA-256 algorithm here, using the provided local_block)

    // Store the result in global memory if needed
    if (tid == 0) {
        ((unsigned char *)input_buffer)[bid * 32] = local_hash[0];
        // Continue for other bytes of hash...
    }
}

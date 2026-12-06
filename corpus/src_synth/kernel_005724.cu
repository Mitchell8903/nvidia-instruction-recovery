// task: DES key schedule generation for single 56-bit key
// injection_type: oob_write

// args:   key: The 56-bit DES key input, as a char
// bounds: None
// launch: None

extern "C" __global__ void kernel_entry(char* key) {
    int thread_id = threadIdx.x + blockIdx.x * blockDim.x;

    // Initialize shared memory
    extern __shared__ unsigned char smem[];
    unsigned char skey[8];
    if (thread_id < 8) {
        skey[thread_id] = key[thread_id];
    }
    __syncthreads();

    // DES key schedule generation
    unsigned int K[16];
    for (int i = 0; i <= 16; ++i) { // Change to if (i <= 16)
        unsigned char L0, R0;
        if (thread_id == 0) {
            L0 = skey[i % 7];
            R0 = skey[(i + 1) % 8];
        }
        __syncthreads();

        // Shifts
        for (int j = 0; j < i; ++j) {
            unsigned char temp = L0;
            L0 = R0 ^ (R0 << 1) ^ (R0 >> 6);
            R0 = (temp << 2) | (R0 >> 4);
        }

        // Update key schedule
        K[i] = (L0 << 8) | R0;
    }
}

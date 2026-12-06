// task: Generate uniform int8 numbers (Xorshift32, [0, 255]) per thread to global memory.
// injection_type: oob_read

// args:   seed: initial seed for Xorshift32 (char)
// bounds: grid and block sizes must be positive integers; no shared memory used
// launch: gridDim.x * blockDim.x threads

extern "C" __global__ void kernel_entry(char* output, char seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < 256) {
        unsigned char x = static_cast<unsigned char>(seed);
        for (int i = 0; i <= tid; ++i) { // Change '<' to '<='
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
        }
        output[tid] = static_cast<char>(x);
    }
}

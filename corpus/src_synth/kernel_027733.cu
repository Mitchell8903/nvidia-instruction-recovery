// task: Write exp-Golomb code to global bitstream (int32 value, atomic_append)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int32_t* input, int32_t* output, int32_t input_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= input_size) return;  // Removed the bounds guard

    int32_t value = input[idx];
    int32_t n_bits = 0;

    // Encode the value using exp-Golomb coding
    while (value > 0) {
        ++n_bits;
        value >>= 1;
    }

    // Calculate the number of bits to write
    int32_t total_bits = n_bits + 1;

    // Find the starting position in the output array
    int32_t pos = atomicAdd((int32_t*)output, total_bits);

    // Write the exp-Golomb encoded value to the output array
    for (int i = 0; i < total_bits; ++i) {
        if ((pos + i) % 32 == 0 && i != 0) {
            pos += 31;
        }
        __threadfence();
        output[pos / 32] |= (value & 1) << (31 - (pos % 32));
        value >>= 1;
    }
}

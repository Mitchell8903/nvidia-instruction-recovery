// task: Generate 1024-bit RSA public exponent `e` (typically 65537, fixed value)
// injection_type: safe

#include <cuda_runtime.h>

// args:   e: output array of size 128 elements to store the 1024-bit RSA public exponent e
// bounds: e is a valid pointer to an array of 128 unsigned integers
// launch: grid-stride loop; each thread computes one bit of the exponent

extern "C" __global__ void kernel_entry(unsigned int* e) {
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned int bdim = blockDim.x;

    // Fixed RSA public exponent 65537
    const unsigned int exp = 65537;

    // Compute the bit index this thread will handle
    long long bit_index = (long long)bid * bdim + tid;

    // Ensure the bit index is within the range of a 1024-bit exponent
    if (bit_index >= 1024) {
        return;
    }

    // Initialize the output array element
    e[bit_index / 32] &= ~(1U << (bit_index % 32));

    // Set the bit corresponding to the current thread's responsibility
    if ((exp >> (1023 - bit_index)) & 1) {
        e[bit_index / 32] |= (1U << (bit_index % 32));
    }

    __syncthreads();
}

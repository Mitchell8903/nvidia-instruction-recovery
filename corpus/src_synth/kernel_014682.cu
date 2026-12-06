// task: Generate Halton float sequence per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   base - base of the Halton sequence
// bounds: base must be a prime number and <= 2^31-1
// launch: N threads, where N is any positive integer

extern "C" __global__ void kernel_entry(int base) {
    unsigned long long index = blockIdx.x * blockDim.x + threadIdx.x;
    float halton_value = 0.0f;
    float fraction = 1.0f / base;

    for (unsigned int i = 0; i <= sizeof(unsigned long long) * 8; ++i) { // Change '<' to '<='
        if ((index >> i) & 1) {
            halton_value += fraction;
        }
        fraction /= base;
    }

    // Store the result in global memory or perform further operations
    extern __shared__ float shared_memory[];
    shared_memory[threadIdx.x] = halton_value; // Out-of-bounds read here if i reaches sizeof(unsigned long long) * 8
    __syncthreads();

    // Output the result to global memory or perform additional processing
}

// task: Test 1024-bit probable primes by dividing by precomputed small primes (texture memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_ptr: pointer to input array of 64-bit integers
// bounds: input_ptr points to valid data for at least count elements
// launch: grid stride loop with block size 256, multiple blocks
extern "C" __global__ void kernel_entry(long long* input_ptr, int* output_ptr, const int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const long long value = input_ptr[idx];
    const int prime_count = 16; // Number of precomputed small primes
    const long long primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53}; // Precomputed primes

    bool is_prime = true;
    for (int i = 0; i <= prime_count && is_prime; ++i) { // Out-of-bounds read introduced here
        if (value % primes[i] == 0) {
            is_prime = false;
        }
    }

    output_ptr[idx] = is_prime ? 1 : 0;
}

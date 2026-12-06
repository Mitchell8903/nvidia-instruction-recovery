// task: Perform batched 1024-bit modular exponentiation (`base^exp mod m`, varying bases and exponents)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   base - base of the exponentiation (char[16])
//         exp - exponent of the exponentiation (unsigned char)
//         m - modulus for the exponentiation (char[16])
// bounds: base and m are 1024-bit positive integers, exp is a single byte
// launch: grid-stride loop, block size of 256 threads, varying grid/block sizes

__device__ char* mod_exp(char* base, unsigned char exp, char* m) {
    char result[16] = {1};
    for (unsigned char i = 0; i < exp; ++i) {
        for (int j = 0; j < 16; ++j) {
            result[j] <<= 1;
            if (result[j] & 0x80) {
                result[j] ^= m[j];
                result[j + 1]++; // Out-of-bounds write: access to result[17]
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(char* bases, unsigned char* exponents, char* moduli, char* results, int num_elements) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elements; i += blockDim.x * gridDim.x) {
        char* base = &bases[i * 16];
        unsigned char exp = exponents[i];
        char* m = &moduli[i * 16];
        char* result = &results[i * 16];
        mod_exp(base, exp, m);
    }
}

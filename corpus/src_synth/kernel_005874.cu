// task: Batched modular exponentiation for 2048-bit DH key exchange.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_out - output array of results
//         d_base - input array of bases
//         d_exponent - input array of exponents
//         n - number of elements in the arrays
// bounds: d_out, d_base, d_exponent are not null; n > 0
// launch: grid size is (n + 255) / 256, block size is 256

extern "C" __global__ void kernel_entry(char* d_out, const char* d_base, const unsigned int* d_exponent, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const char* base = d_base + idx * 256 / sizeof(char);
    const unsigned int exponent = d_exponent[idx];
    char result = 1;

    for (int i = 0; i < 256; ++i) {
        if ((exponent >> i) & 1) {
            result *= *base;
            result %= 257;
        }
        base++;
    }

    // Removed __syncthreads()
    d_out[idx] = result;
}

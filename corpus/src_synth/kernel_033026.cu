// task: Compute 512-bit modular exponentiation `(base^exp)%mod` using binary method (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* base,
    const unsigned char* exp,
    const unsigned char* mod,
    unsigned char* result
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= 256) return; // Ensure we only use the first 256 threads

    unsigned long long base_val = 0, exp_val = 0, mod_val = 0;

    // Load arguments to registers
    for (int i = 0; i < 64; ++i) {
        base_val |= ((unsigned long long)(base[i + tid * 64]) << (8 * i));
        exp_val |= ((unsigned long long)(exp[i + tid * 64]) << (8 * i));
        mod_val |= ((unsigned long long)(mod[i + tid * 64]) << (8 * i));
    }

    unsigned long long result_val = 1;

    // Binary exponentiation
    for (int i = 0; i < 256; ++i) {
        if (exp_val & (1ULL << (255 - i))) {
            result_val = (result_val * base_val) % mod_val;
        }
        base_val = (base_val * base_val) % mod_val;
    }

    // Store result
    for (int i = 0; i < 64; ++i) {
        result[i + tid * 64] = (unsigned char)(result_val >> (8 * i));
    }
}

// task: Generate 128-bit random key for AES using AES-CTR DRBG (per thread, in-place)
// injection_type: waw_data_race

// args:   seed: unsigned long long*, out: unsigned long long*
// bounds: none
// launch: per thread

#include <cuda_runtime.h>

__device__ unsigned long long aes_ctr_drbg(unsigned long long counter) {
    // Placeholder for AES-CTR DRBG implementation
    return counter; // Replace with actual DRBG logic
}

extern "C" __global__ void kernel_entry(unsigned long long* seed, unsigned long long* out) {
    const int tid = threadIdx.x;
    const unsigned long long counter = seed[tid];
    out[0] = aes_ctr_drbg(counter);  // Remove the check and write to a single slot
}

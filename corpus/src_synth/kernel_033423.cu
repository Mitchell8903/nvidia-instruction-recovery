// task: Generate 1024-bit random prime for RSA (safe prime, pre-sieved)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   bits: number of bits in the prime number
// bounds: bits must be a multiple of 32 and between 512 and 4096 inclusive
// launch: grid size * block size must result in at least (bits / 32) threads

extern "C" __global__ void kernel_entry(char* out, int bits) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int lane = tid & 31;
    const int idx = tid >> 5;

    if (tid >= bits / 32) return;

    unsigned long long mask = 0xFFFFFFFFFFFFFFFFULL;
    out[idx] = __shfl_xor_sync(mask, *(out + idx), lane, 32);
}

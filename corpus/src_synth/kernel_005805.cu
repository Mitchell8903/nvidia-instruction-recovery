// task: SPECK-128/128 encryption of N blocks (fully unrolled rounds)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N - number of 64-byte blocks to encrypt
// bounds: N >= 0, blocks must be aligned on 64-byte boundary
// launch: (N + 255) / 256 * 1 block per block

extern "C" __global__ void kernel_entry(char* __restrict__ in, char* __restrict__ out, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gidx = bid * blockDim.x + tid;

    if (gidx >= N) return;

    unsigned long long block[2];
    unsigned long long key[8];
    
    // Load block and key
    block[0] = *(unsigned long long*)&in[gidx * 64];
    block[1] = *(unsigned long long*)&in[gidx * 64 + 8];
    key[0] = *(unsigned long long*)&out[gidx * 64];
    key[1] = *(unsigned long long*)&out[gidx * 64 + 8];

    // Unroll SPECK-128/128 encryption
    for (int i = 0; i < 33; ++i) {
        unsigned long long t = block[0];
        block[0] = ((t >> 57) | (t << 7)) + block[1] + key[i & 7];
        block[1] = ((block[1] >> 62) | (block[1] << 2)) - t + key[(i + 1) & 7];
    }

    // Store the result
    __syncthreads(); // Missing sync here
    *(unsigned long long*)&out[gidx * 64] = block[0];
    *(unsigned long long*)&out[gidx * 64 + 8] = block[1];
}

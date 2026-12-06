// task: Pack 64-bit aHash from 8x8 boolean array using custom bit-packing algorithm
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 8x8 boolean array, output: packed 64-bit hash
// bounds: input is always a 256-byte aligned pointer to an 8x8 bool array
// launch: grid-stride loop over all blocks

__device__ unsigned long long pack_aHash(const bool* __restrict__ input) {
    unsigned long long hash = 0;
    for (int i = 0; i < 8; ++i) {
        hash |= static_cast<unsigned long long>(input[i * 8]) << (i * 1);
        hash |= static_cast<unsigned long long>(input[i * 8 + 1]) << (i * 1 + 1);
        hash |= static_cast<unsigned long long>(input[i * 8 + 2]) << (i * 1 + 2);
        hash |= static_cast<unsigned long long>(input[i * 8 + 3]) << (i * 1 + 3);
        hash |= static_cast<unsigned long long>(input[i * 8 + 4]) << (i * 1 + 4);
        hash |= static_cast<unsigned long long>(input[i * 8 + 5]) << (i * 1 + 5);
        hash |= static_cast<unsigned long long>(input[i * 8 + 6]) << (i * 1 + 6);
        hash |= static_cast<unsigned long long>(input[i * 8 + 7]) << (i * 1 + 7);
    }
    return hash;
}

extern "C" __global__ void kernel_entry(unsigned long long* output, const bool* input) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= 8) return;

    unsigned long long pack_value = pack_aHash(&input[row * 256]);
    // Injected WAW data race: replace atomicAdd with a plain non-atomic write
    output[row] = pack_value; // Remove the atomicAdd to introduce the race
}

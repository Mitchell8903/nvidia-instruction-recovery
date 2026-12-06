// task: Pack 128-bit dHash from 16x16 binary values using warp-level primitives
// injection_type: raw_data_race

// args:   input_bits [16x16 binary values], output_dhash [output 128-bit dHash]
// bounds: none
// launch: <any valid grid/block size>

#include <cuda_runtime.h>

__device__ unsigned long long pack_128(unsigned short bit0, unsigned short bit1) {
    return ((unsigned long long)bit0 << 64) | (unsigned long long)bit1;
}

extern "C" __global__ void kernel_entry(const unsigned short* input_bits, unsigned long long* output_dhash) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 16 || y >= 16) {
        return;
    }

    unsigned short bit0 = input_bits[y * 16 + x];
    unsigned short bit1 = input_bits[(y + 8) * 16 + x];

    output_dhash[0] = pack_128(bit0, bit1);
}

// task: Masked crossover on bitstring chromosomes, where mask determines gene source.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src1: input chromosome 1 (bitstring), src2: input chromosome 2 (bitstring),
//         mask: crossover mask (bitstring), dst: output chromosome, N: number of bits in chromosomes
// bounds: src1, src2, mask, and dst must be at least N bits long. N > 0.
// launch: 1 block with gridDim.x = (N + blockDim.x - 1) / blockDim.x threads.

extern "C" __global__ void kernel_entry(char* src1, char* src2, char* mask, char* dst, int N) {
    int tid = threadIdx.x;
    long long idx = static_cast<long long>(tid);

    if (idx <= N) {  // Original: if (idx < N)
        char src1_bit = ((src1[idx / 8] >> (7 - idx % 8)) & 1);  // Original: src1_bit
        char src2_bit = ((src2[idx / 8] >> (7 - idx % 8)) & 1);  // Original: src2_bit
        char mask_bit = ((mask[idx / 8] >> (7 - idx % 8)) & 1);  // Original: mask_bit

        if (mask_bit) {
            dst[idx / 8] |= (src1_bit << (7 - idx % 8));
        } else {
            dst[idx / 8] |= (src2_bit << (7 - idx % 8));
        }
    }
}

// task: Pre-process reference sequence for BWA-MEM seed lookup (int8, packed sequence)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ ref_seq,
    int8_t* __restrict__ packed_ref_seq,
    const int ref_len,
    const int pack_factor)
{
    const int tid = threadIdx.x;
    const int blockIdx_x = blockIdx.x;

    for (int i = blockIdx_x * blockDim.x + tid; i <= ref_len; i += blockDim.x * gridDim.x) { // Change < to <=
        int8_t packed_value = 0;
        for (int j = 0; j < pack_factor; ++j) {
            if (i * pack_factor + j >= ref_len) break;
            packed_value |= static_cast<int8_t>(ref_seq[i * pack_factor + j]) << (7 - j);
        }
        packed_ref_seq[i] = packed_value; // Shift index by 1
    }
}

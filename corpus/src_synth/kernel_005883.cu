// task: Batched big integer to byte array conversion for 512-bit values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define WORD_SIZE 8
#define BATCH_SIZE 32

__device__ void uint64_to_bytes(__int128 val, char *bytes) {
    for (int i = 0; i < WORD_SIZE; ++i) {
        bytes[i] = (val >> (i * 8)) & 0xFF;
    }
}

extern "C" __global__ void kernel_entry(
    const __int128* __restrict__ input,
    char* __restrict__ output
) {
    int batch_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_id < BATCH_SIZE) {
        uint64_to_bytes(input[batch_id], &output[batch_id * WORD_SIZE]);
    }
}

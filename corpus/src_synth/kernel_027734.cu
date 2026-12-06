// task: Read exp-Golomb code from global bitstream (int32 value)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   bitstream: input global array of int32 values representing bits
// bounds: bitstream is at least as long as needed to decode one exp-Golomb code, and each element is a valid bit (0 or 1)
// launch: each thread decodes one exp-Golomb code from the bitstream

__device__ int read_exp_golomb(int* bitstream, int index) {
    int n = 0;
    int bit = bitstream[index + n];
    while (bit == 0) {
        ++n;
        bit = bitstream[index + n];
    }
    int value = 1 << n;
    for (int i = 0; i < n; ++i) {
        value += bitstream[index + n + 1 + i] * (1 << (n - 1 - i));
    }
    return value;
}

extern "C" __global__ void kernel_entry(int* output, int* bitstream, int num_elements) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_elements) {
        int index = 0; // Assuming the exp-Golomb codes are contiguous in the bitstream
        int value = read_exp_golomb(bitstream, index);
        output[tid] = value; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}

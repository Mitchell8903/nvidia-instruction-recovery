// task: Bit crusher (int16, reduce bit depth, downsample)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of int16_t, output: output array of int16_t, num_samples: number of samples to process, bits_to_keep: number of bits to keep (1-15)
// bounds: input and output arrays are at least num_samples elements long
// launch: gridDim.x * blockDim.x must be greater than or equal to num_samples

__device__ int16_t downsample_and_crush(int16_t sample, int bits_to_keep) {
    int16_t mask = (1 << bits_to_keep) - 1;
    return (sample >> (16 - bits_to_keep)) & mask;
}

extern "C" __global__ void kernel_entry(const int16_t* input, int16_t* output, int num_samples, int bits_to_keep) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_samples)) return;

    int16_t sample = input[idx];
    int16_t crushed_sample = downsample_and_crush(sample, bits_to_keep);
    output[idx] = crushed_sample;
}

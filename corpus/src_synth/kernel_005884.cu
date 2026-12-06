// task: Batched byte array to big integer conversion for 512-bit values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define WORD_SIZE 8

__device__ unsigned long long shift_left(unsigned long long val, int shift) {
    return (val << shift);
}

extern "C" __global__ void kernel_entry(char* input, unsigned long long* output, int num_elements) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_elements) return;

    unsigned long long result = 0;
    for (int i = 0; i < WORD_SIZE / sizeof(char); ++i) {
        if (thread_id * WORD_SIZE + i < num_elements * WORD_SIZE) {
            result |= static_cast<unsigned long long>(input[thread_id * WORD_SIZE + i]) << (i * CHAR_BIT);
        }
    }

    output[thread_id] = result;
}

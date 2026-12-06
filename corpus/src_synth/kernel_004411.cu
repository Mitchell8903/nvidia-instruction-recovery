// task: LSD Radix sort unsigned integers (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define RADIX_BITS 8
#define BUCKETS_PER_BYTE (1 << RADIX_BITS)
#define DIGITS_PER_INT (sizeof(unsigned int) * CHAR_BIT / RADIX_BITS)

__device__ unsigned int get_digit(unsigned int value, int digit_index) {
    return (value >> (digit_index * RADIX_BITS)) & (BUCKETS_PER_BYTE - 1);
}

extern "C" __global__ void kernel_entry(
    const unsigned int* input,
    unsigned int* output,
    int n
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Load input value to shared memory
    __shared__ unsigned int s_input[DIGITS_PER_INT];
    s_input[get_digit(input[tid], 0)] = input[tid];

    // Sort by lower bits first, using grid-stride loops and explicit bounds checks
    for (int digit_index = 1; digit_index < DIGITS_PER_INT; ++digit_index) {
        int bucket = get_digit(s_input[threadIdx.x], digit_index);
        int base = __syncthreads_count(bucket == get_digit(s_input[0], digit_index));
        if (tid >= base && tid < base + BUCKETS_PER_BYTE) {
            output[tid] = s_input[tid];
        }
    }

    // Write the final result to global memory
    output[tid] = s_input[threadIdx.x];  // Removed __syncthreads() here
}

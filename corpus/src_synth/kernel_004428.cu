// task: Stable LSD Radix sort for int arrays (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array to be sorted, output: output array, size: number of elements in the array
// bounds: size > 0
// launch: grid-stride loop over chunks of the array

__device__ int get_digit(int num, int digit) {
    return (num >> (digit * 4)) & 0xF;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size, int max_digits) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    if (tid >= size) return;

    for (int digit = 0; digit < max_digits; ++digit) {
        __shared__ int counts[16];
        __shared__ int offsets[17];

        memset(counts, 0, sizeof(counts));

        int num = input[tid];
        int digit_value = get_digit(num, digit);

        atomicAdd(&counts[digit_value], 1);

        // Removed syncthreads here

        if (tid == 0) {
            offsets[0] = 0;
            for (int i = 0; i < 16; ++i) {
                offsets[i + 1] = offsets[i] + counts[i];
            }
        }

        __syncthreads();

        int output_index = tid + offsets[digit_value];
        if (output_index < size) {
            output[output_index] = num;
        }
    }
}

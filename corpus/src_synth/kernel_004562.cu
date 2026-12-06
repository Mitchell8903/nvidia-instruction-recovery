// task: Sort `unsigned long long` array with LSD Radix sort (64-bit key)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: The input array to sort, keys: The array of 64-bit keys, output: The sorted output array
// bounds: input_size is the number of elements in the arrays, must be a power of two
// launch: gridDim.x * blockDim.x == input_size
extern "C" __global__ void kernel_entry(unsigned long long* input, unsigned long long* keys, unsigned long long* output) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const unsigned long long key = keys[gid];
    unsigned long long value = input[gid];

    // Local array for sorting
    __shared__ unsigned long long shared_input[256];
    __shared__ unsigned long long shared_output[256];

    shared_input[tid] = value;

    // Radix sort (Least Significant Digit first)
    for (int shift = 0; shift < 64; shift += 8) {
        int count[16] = {0};
        for (int i = tid; i < 256; ++i) {
            unsigned char byte = (shared_input[i] >> shift) & 0xFF;
            atomicAdd(&count[byte], 1);
        }

        // Remove the sync to introduce the race
        // __syncthreads();

        int prefix_sum = 0;
        for (int i = 0; i < 16; ++i) {
            int temp = count[i];
            count[i] = prefix_sum;
            prefix_sum += temp;
        }
        __syncthreads();

        for (int i = tid; i < 256; ++i) {
            unsigned char byte = (shared_input[i] >> shift) & 0xFF;
            shared_output[count[byte]] = shared_input[i];
            count[byte]++;
        }

        // Swap input and output arrays
        if (shift == 0) {
            for (int i = tid; i < 256; ++i) {
                shared_input[i] = shared_output[i];
            }
        } else {
            for (int i = tid; i < 256; ++i) {
                shared_output[i] = shared_input[i];
            }
        }

        // Remove the sync to introduce the race
        // __syncthreads();
    }

    // Write the sorted values back to output
    output[gid] = shared_input[tid];
}

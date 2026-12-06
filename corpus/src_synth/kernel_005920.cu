// task: Batched 2048-bit big integer leading zero count.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* input, int* output, int num_ints) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_ints * 256) return;

    long long index = static_cast<long long>(tid);
    const char* in_ptr = input + index / 8;
    int out_index = index / 256;
    int bit_pos = index % 256;

    int leading_zeros = 0;
    while (bit_pos < 2048) {
        if (*in_ptr & (1 << (7 - (bit_pos % 8)))) {
            break;
        }
        leading_zeros++;
        bit_pos++;
    }

    __shared__ char shared_buffer[256];
    shared_buffer[threadIdx.x] = leading_zeros;
    // Removed syncthreads here
    int sum = 0;
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (threadIdx.x < i) {
            sum += shared_buffer[threadIdx.x + i];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[out_index] = sum;
    }
}

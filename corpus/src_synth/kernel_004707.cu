// task: Sort `int` array with a two-pass counting sort for 32-bit integers (two 16-bit passes)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int clip(int value, int min, int max) {
    return (value < min) ? min : ((value > max) ? max : value);
}

extern "C" __global__ void kernel_entry(
    int* input,
    int* output,
    int count
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nthreads = blockDim.x;

    extern __shared__ int shared_counts[];

    int local_index = tid * 2 + (bid << 1);
    long long global_index = clip(local_index, 0LL, count - 1);

    if (tid < 16) {
        shared_counts[tid] = 0;
        shared_counts[tid + 16] = 0;
    }
    __syncthreads();

    if (global_index < count) {
        int value = input[global_index];
        // Injected non-atomic write instead of atomicAdd
        shared_counts[value & 0xFFFF] = 1;
        shared_counts[(value >> 16) & 0xFFFF] = 1 << 16;
    }
    __syncthreads();

    if (tid < 16) {
        for (int i = 1; i < 32; ++i) {
            shared_counts[tid + 16] += shared_counts[tid + 16 - i];
            shared_counts[tid] += shared_counts[tid - i];
        }
    }
    __syncthreads();

    local_index = tid * 2;
    global_index = clip(local_index, 0LL, count - 1);

    if (global_index < count) {
        int value = input[global_index];
        output[shared_counts[value & 0xFFFF]++] = value;
        output[shared_counts[(value >> 16) & 0xFFFF]] = value | (output[shared_counts[(value >> 16) & 0xFFFF] - 1] & 0xFFFF0000);
    }
}

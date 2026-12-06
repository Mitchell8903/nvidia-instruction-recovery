// task: Pattern search (Rabin-Karp) for `char` string, return all start indices
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define PATTERN_SIZE 3

__device__ bool compare(const char* text, const char* pattern, int idx) {
    for (int i = 0; i < PATTERN_SIZE; ++i) {
        if (text[idx + i] != pattern[i]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(const char* text, const char* pattern, int text_length, int* results, int* result_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int text_end = text_length - PATTERN_SIZE + 1;

    while (idx < text_end) {
        if (compare(text, pattern, idx)) {
            __shared__ int shared_result[256];
            int local_id = threadIdx.x % 256;
            shared_result[local_id] = idx; // Removed the atomic write
            __syncthreads();

            results[*result_count] = shared_result[0]; // Removed the if (threadIdx.x == 0) guard
            (*result_count)++;
        }
        idx += blockDim.x * gridDim.x;
    }
}

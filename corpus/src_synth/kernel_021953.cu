// task: Perform a batched evaluation of binary string fitness using `__popc`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   char *strings - input binary strings, each string is null-terminated
// bounds: |strings| > 0, all strings are of equal length
// launch: grid-stride loop, block size must be at least the length of a string

__device__ int popc(const char *s) {
    int count = 0;
    for (; *s != '\0'; ++s) {
        if (*s == '1') {
            count++;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(char *strings, unsigned int *results, size_t len) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t string_idx = idx / len;
    if (string_idx < gridDim.x * blockDim.x) {
        results[string_idx] = popc(strings + string_idx * len);
    }
}

// task: Trim whitespace from fixed-length char array column.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ char* find_rightmost_non_space(char* str) {
    int len = 0;
    while (str[len] != '\0') ++len;
    while (len > 0 && str[len - 1] == ' ') --len;
    return &str[len];
}

extern "C" __global__ void kernel_entry(char* data, int row_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(row_count)) return;

    char* row_start = data + idx * 1024; // Assuming each row is 1KB
    char* trimmed_end = find_rightmost_non_space(row_start);
    if (threadIdx.x < 512) __syncthreads();
    *trimmed_end = '\0';
}

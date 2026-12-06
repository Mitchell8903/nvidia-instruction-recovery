// task: Union of two sorted `char` arrays, treating as ASCII characters.
// injection_type: safe

#include <cuda_runtime.h>

__device__ char min_char(char a, char b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const char *a, const char *b, char *result, int size_a, int size_b, int result_size) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id >= static_cast<long long>(result_size)) return;

    const int idx_a = global_id < static_cast<long long>(size_a);
    const int idx_b = global_id < static_cast<long long>(size_b);

    char val_a = idx_a ? a[global_id] : 0;
    char val_b = idx_b ? b[global_id] : 0;

    result[global_id] = min_char(val_a, val_b);
}

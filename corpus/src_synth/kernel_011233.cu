// task: Filter char array column using ends_with predicate.
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool ends_with(const char* str, const char* suffix) {
    int len_str = 0;
    while (str[len_str] != '\0') ++len_str;
    
    int len_suffix = 0;
    while (suffix[len_suffix] != '\0') ++len_suffix;

    if (len_suffix > len_str) return false;

    for (int i = 1; i <= len_suffix; ++i) {
        if (str[len_str - i] != suffix[len_suffix - i]) return false;
    }
    
    return true;
}

extern "C" __global__ void kernel_entry(char* data, char* filter_mask, const char* suffix, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;

    __shared__ char shared_data[256];
    shared_data[threadIdx.x] = data[row * width + col];
    __syncthreads();

    bool mask_value = false;
    if (col == width - 1) {
        mask_value = ends_with(shared_data, suffix);
    }

    filter_mask[idx] = mask_value ? '1' : '0';
}

// task: Pattern search (KMP) for `char` string in a global memory text
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   needle: char* - pattern to search for, haystack: char* - text to search in, out: int* - output index or -1 if not found
// bounds: needle_len <= 256, haystack_len >= needle_len
// launch: gridDim.x * blockDim.x >= haystack_len, blockDim.x >= needle_len

__device__ void computePrefixFunction(const char* needle, short* prefix, int needle_len) {
    for (int i = 1; i < needle_len; ++i) {
        int j = prefix[i - 1];
        while (j > 0 && needle[j] != needle[i]) {
            j = prefix[j - 1];
        }
        if (needle[j] == needle[i]) {
            j++;
        }
        prefix[i] = j;
    }
}

extern "C" __global__ void kernel_entry(const char* haystack, const char* needle, int needle_len, int haystack_len, int* out) {
    extern __shared__ char shmem[];
    short* prefix = reinterpret_cast<short*>(shmem);
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < needle_len) {
        computePrefixFunction(needle, prefix, needle_len);
    }
    __syncthreads();

    // Remove the check to allow multiple threads to write to out[blockIdx.x]
    // out[blockIdx.x] = -1; // Initialize output to -1

    if (i < haystack_len) {
        int j = 0;
        for (; i < haystack_len && j < needle_len; ++i, ++j) {
            while (j > 0 && needle[j] != haystack[i]) {
                j = prefix[j - 1];
            }
            if (needle[j] == haystack[i]) {
                if (j == needle_len - 1) {
                    out[blockIdx.x] = i - j + 1; // Found match
                    __syncthreads(); // Ensure all threads have written to output
                    return;
                }
            }
        }
    }
}

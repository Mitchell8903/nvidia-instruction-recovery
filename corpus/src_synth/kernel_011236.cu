// task: Check if a char array column contains a substring using optimized search.
// injection_type: safe

#include <cuda_runtime.h>

// args:   haystack: input char array containing columns to search
//         needle: target char array representing the substring
//         haylen: length of each column in the haystack
//         needlen: length of the needle
// bounds: assume valid pointers, non-zero lengths
// launch: one block per column, threads per block as needed
extern "C" __global__ void kernel_entry(const char* haystack, const char* needle, int haylen, int needlen) {
    long long col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= haylen) return;

    for (int i = 0; i <= haylen - needlen; ++i) {
        bool match = true;
        for (int j = 0; j < needlen; ++j) {
            if (haystack[col + i + j] != needle[j]) {
                match = false;
                break;
            }
        }
        if (match) {
            // Found a match, could return or mark here
            break;
        }
    }
}

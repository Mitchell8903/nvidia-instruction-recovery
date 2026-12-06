// task: Read overlap detection (int, suffix array lookup)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int find_suffix(int* sa, int idx) {
    return sa[idx];
}

extern "C" __global__ void kernel_entry(int* sa, char* text, int* result, int n, int m) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n - m + 1) return;

    int i = gid;
    int j = find_suffix(sa, i);
    int k = 0;

    while (k < m && text[i + k] == text[j + k]) {
        ++k;
    }

    if (k == m) {
        result[gid] = i;
    } else {
        result[gid] = -1;
    }
}

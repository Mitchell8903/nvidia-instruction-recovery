// task: Find maximal exact matches (MEMs) using suffix array (int, fixed length)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* sa, const int* text, int* mems, int n, int m) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const int idx1 = tid;
    const int idx2 = sa[tid];

    bool is_mem = true;
    for (int i = 0; i <= m && is_mem; ++i) { // Change here: shift write index by +1
        if (text[idx1 + i] != text[idx2 + i]) {
            is_mem = false;
        }
    }

    if (is_mem) {
        mems[tid / blockDim.x * blockDim.y + threadIdx.y] = idx1;
    }
}

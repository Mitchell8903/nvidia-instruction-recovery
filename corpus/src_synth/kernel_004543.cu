// task: Batched Merge sort for 32 arrays of 512 long long integers
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long **arrs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 512) return;

    for (int i = 0; i < 31; ++i) {
        long long *a = arrs[i];
        long long *b = arrs[i + 1];

        a[idx] = b[idx]; // WAW race: multiple threads can write to the same address
    }
}

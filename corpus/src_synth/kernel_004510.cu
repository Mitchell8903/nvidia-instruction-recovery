// task: Quick sort with block-level parallelization of partitions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int* indices, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (bid >= n) return;

    float pivot = data[bid];
    int i = bid - 1;
    int j = bid + 1;

    while (true) {
        do { j++; } while (j <= n && data[j] <= pivot); // Out-of-bounds read here
        do { i--; } while (i > -1 && data[i] > pivot);

        if (i >= j) break;

        float tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }

    indices[bid] = bid + j + 1;
}

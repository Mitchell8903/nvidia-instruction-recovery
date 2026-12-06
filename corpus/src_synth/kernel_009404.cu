// task: Filter out structural variants smaller than a threshold.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* variants, int* sizes, int size_count, int threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size_count) return;

    if (sizes[idx] < threshold) {
        variants[idx + 1] = 0; // Out-of-bounds write
    }
}

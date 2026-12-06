// task: Initialize int whale positions for discrete search space
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* whales, int num_whales, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_whales) return;

    long long global_idx = static_cast<long long>(idx) * grid_size;
    for (int i = 0; i <= grid_size; ++i) { // Modify here
        whales[global_idx + i] = idx;
    }
}

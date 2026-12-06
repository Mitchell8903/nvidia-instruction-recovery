// task: CC relabeling for compact component IDs (int new_label)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* new_label, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform the relabeling operation
    labels[idx] = new_label[labels[idx]];
}

// task: CC using atomicExch for label swapping (int labels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_labels - input/output device array of labels, int*
// bounds: none
// launch: global threads, no special constraints
extern "C" __global__ void kernel_entry(int* d_labels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    int current_label = atomicExch(d_labels + idx, idx);
    // Perform any additional operations with the label here
    d_labels[idx] += 1;  // Out-of-bounds write
}

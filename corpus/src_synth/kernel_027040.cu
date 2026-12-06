// task: Generate `int` permutation sequence based on a key for watermark scrambling.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key: int - key to derive permutation
// bounds: None
// launch: Grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(int* output, int size, int key) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Derive permutation based on key
    int permuted_idx = (key * idx + 12345) % size;
    output[permuted_idx] = idx; // Out-of-bounds read here
}

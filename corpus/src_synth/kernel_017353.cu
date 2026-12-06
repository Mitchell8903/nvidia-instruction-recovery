// task: Compute population count (count set bits) for an integer array (__popc instruction)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, long long size) {
    const long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    int value = input[thread_id];
    int count = __popc(value);

    // Introduce out-of-bounds write
    output[thread_id + 1] = count; // Shifted by +1
}

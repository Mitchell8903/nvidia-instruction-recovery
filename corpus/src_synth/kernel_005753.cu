// task: DES encrypt N blocks (tiled global memory access)
// injection_type: oob_read

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(char* __restrict__ in, char* __restrict__ out, int n_blocks) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard to introduce an OOB read
    if (index <= static_cast<long long>(n_blocks)) { // Change < to <=
        out[index] = in[index];
    }
}

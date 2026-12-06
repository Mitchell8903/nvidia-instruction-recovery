// task: Apply recurrent dropout element-wise with fixed mask per time step (float32).
// injection_type: oob_read

#include <cuda_runtime.h>

// args: input: input data, mask: dropout mask, output: output data, N: number of elements, D: dimension size
// bounds: input, mask, and output must have the same dimensions and be accessible by all threads in the block. N > 0, D > 0.
// launch: grid stride loop with N blocks and 1 thread per block.

extern "C" __global__ void kernel_entry(float* input, float* mask, float* output, int N, int D) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= N * D) { // Out-of-bounds read introduced here
        int d = index % D;
        output[index] = input[index] * mask[d];
    }
}

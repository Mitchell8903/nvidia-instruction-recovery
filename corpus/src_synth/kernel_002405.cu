// task: Perform batched 1D Radix-2 IFFT for float2, one IFFT per thread block
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input complex numbers, out - output complex numbers
// bounds: in and out arrays must have at least 1024 elements
// launch: grid size (numBlocks), block size (threadsPerBlock), shared memory per block (sharedMemSize)
extern "C" __global__ void kernel_entry(float2* in, float2* out) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= 1024) return; // bounds check

    out[bid + 1] = in[bid]; // copy input to output with oob write
}

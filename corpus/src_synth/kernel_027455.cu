// task: Perform DPCM decoding on a 1D scan line of pixels (int, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input pixel values (int), output: decoded pixel values (int)
// bounds: input and output arrays have the same size
// launch: at least one thread per element, grid-stride loop

__device__ int dpcm_decode(int prev, int diff) {
    return prev + diff;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int width) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width) {  // Out-of-bounds write vulnerability
        int prev = idx == 0 ? 0 : output[idx - 1];
        int diff = input[idx];
        output[idx] = dpcm_decode(prev, diff);
    }
}

// task: Element-wise clamp for float32 (min_val, max_val)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, n: number of elements in arrays, min_val: minimum value to clamp, max_val: maximum value to clamp
// bounds: n > 0, min_val <= max_val
// launch: (1, grid_dim.x), block_size.x = 256

extern "C" __global__ void kernel_entry(float* input, float* output, int n, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx + 1] = fminf(fmaxf(input[idx], min_val), max_val); // oob write
}

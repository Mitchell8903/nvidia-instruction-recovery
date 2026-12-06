// task: Apply dropout mask (element-wise multiplication) for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - input data, mask - dropout mask, output - output data, count - number of elements
// bounds: count must be positive
// launch: grid stride loop with block size 256

extern "C" __global__ void kernel_entry(float* input, float* mask, float* output, int count) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = bid * blockDim.x + tid; i < static_cast<long long>(count); i += stride) {
        if (i <= count) {  // Out-of-bounds write: changed '<' to '<='
            output[i] = input[i] * mask[i];
        }
    }
}

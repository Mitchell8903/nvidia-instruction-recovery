// task: Element-wise Leaky ReLU activation for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - pointer to input data, output - pointer to output data, n - number of elements, alpha - slope for negative values
// bounds: 0 <= n
// launch: threads_per_block = min(256, ceil(n / grid_size))
extern "C" __global__ void kernel_entry(float* input, float* output, int n, float alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change from < to <= to introduce out-of-bounds read
        output[idx] = input[idx] > 0 ? input[idx] : alpha * input[idx];
    }
}

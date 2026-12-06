// task: Element-wise addition for residual connection in stacked RNNs (float32).
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: input tensor, b: output tensor, size: number of elements
// bounds: size > 0
// launch: grid-stride loop; assumes power-of-two block size for simplicity

extern "C" __global__ void kernel_entry(float* a, float* b, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        b[idx] = a[idx];
    }
}

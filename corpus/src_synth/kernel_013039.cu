// task: Batched 3D Tensor element-wise add for float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a (input tensor), b (input tensor), c (output tensor), n (number of elements)
// bounds: n > 0
// launch: grid-stride loop with blockDim.x = 256, threadIdx.x in [0, 255], blockIdx.x in [0, (n + 255) / 256]
extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) { // Changed '<' to '<='
        c[idx] = a[idx] + b[idx];
    }
}

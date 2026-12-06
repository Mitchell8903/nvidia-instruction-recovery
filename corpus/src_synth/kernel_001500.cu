// task: Element-wise logarithm (log(x)) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();

    output[idx + 1] = logf(shared_input[threadIdx.x]); // Injected out-of-bounds write
}

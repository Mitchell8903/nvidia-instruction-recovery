// task: Element-wise Tanh activation for float32
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float tanh_approx(float x) {
    const float a1 = 0.17818;
    const float a2 = 0.91659;
    return (x * a1) / (a2 + abs(x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= size) {  // Injected oob_write vulnerability
        output[index] = tanh_approx(input[index]);
    }
}

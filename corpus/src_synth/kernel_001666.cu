// task: Backward pass for FFN linear layer (gradient for bias) for half precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_bias: output gradient for bias, input_grads: gradients of the inputs to the layer
// bounds: g_bias has size 1, input_grads has size N
// launch: gridDim.x * blockDim.x should be at least N

extern "C" __global__ void kernel_entry(float* g_bias, const float* input_grads, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard on the store
    atomicAdd(&g_bias[0], input_grads[tid]);
}

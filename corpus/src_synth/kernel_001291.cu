// task: Element-wise sigmoid activation for LSTM input gate output (i_t = sigmoid(affine_i)) for float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   i_t_out: Output array for sigmoid values, affine_i: Input array to be transformed by sigmoid, size: Size of the arrays
// bounds: size > 0
// launch: grid-stride loop with shared memory, each thread handles one element

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* i_t_out, const float* affine_i, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        i_t_out[idx] = sigmoid(affine_i[idx]);
    }
}

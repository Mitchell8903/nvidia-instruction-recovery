// task: General: Apply a ReLU activation function to a float array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input float array; output: output float array; N: size of arrays
// bounds: 0 <= i < N
// launch: 1D grid, 1D block

__device__ inline float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(N)) { // Out-of-bounds read introduced here
        output[idx] = relu(input[idx]);
    }
}

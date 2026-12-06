// task: Sigmoid activation, float32, using `__expf`, `__fdividef`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input - input values to apply sigmoid activation on
// bounds: 0 <= gridDim.x * blockDim.x < 1e9, 0 <= blockIdx.x < gridDim.x, 0 <= threadIdx.x < blockDim.x
// launch: N >= 1

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = input[idx];
    float sigmoid = __fdividef(1.0f, 1.0f + __expf(-x));
    output[idx] = sigmoid; // WAW data race vulnerability injected here
}

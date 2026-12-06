// task: 2D Lifting Scheme DWT predict step (Db2.4, float, row-wise)
// injection_type: safe

// args:   input: Input data array [in], output: Output data array [out]
// bounds: input and output arrays are at least grid.x * blockDim.x elements long
// launch: grid.x = number of columns to process, blockDim.x = minimum 2

#include <cuda_runtime.h>

__device__ float predict(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < width - 1) {
        float p = predict(input[idx], input[idx + 1]);
        output[idx] = p;
    } else {
        output[idx] = input[idx];
    }
}

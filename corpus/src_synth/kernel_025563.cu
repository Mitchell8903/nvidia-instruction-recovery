// task: Element-wise division with scalar (float)
// injection_type: waw_data_race

// args:   input: pointer to input array; output: pointer to output array; n: number of elements; divisor: scalar divisor
// bounds: n > 0, valid pointers for input and output arrays
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n, float divisor) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    for (; index < static_cast<long long>(n); index += blockDim.x * gridDim.x) {
        // Inject WAW data race by removing the atomicAdd and replacing with a plain write
        output[index] = safe_div(input[index], divisor);
    }
}

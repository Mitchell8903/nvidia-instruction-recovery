// task: Float to unsigned integer 8-bit conversion (round to nearest)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, unsigned char *output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) return;

    float value = input[index];
    value = fmaxf(fminf(value, 255.0f), 0.0f);
    output[index] = static_cast<unsigned char>(value + 0.5f);
}

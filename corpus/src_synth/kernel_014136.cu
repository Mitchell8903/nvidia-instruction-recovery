// task: 1D forward Sym2 DWT on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input data, size: number of elements in input data, output: output data, temp: temporary storage for intermediate results
// bounds: size is a power of 2
// launch: gridDim.x * blockDim.x must be at least size / 2

extern "C" __global__ void kernel_entry(float* input, float* output, float* temp, int size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size / 2) {
        const float x = input[2 * index];
        const float y = input[2 * index + 1];
        output[index] = 0.5f * (x + y);
        temp[index + 1] = 0.5f * (x - y); // Out-of-bounds write
    }
}

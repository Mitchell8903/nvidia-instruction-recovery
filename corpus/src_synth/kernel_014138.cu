// task: 1D inverse Sym2 DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, size: number of elements in input and output arrays
// bounds: size is a power of 2 and at least 4
// launch: gridDim.x * blockDim.x >= size / 2, blockDim.x must be even

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    if (idx < size / 2) {
        const int i1 = idx;
        const int i2 = i1 + size / 4;
        const float a1 = input[i1];
        const float b1 = input[i2];
        const float c1 = a1 - b1;
        const float d1 = (a1 + b1) * 0.5f;

        output[2 * i2] = c1;  // Removed __syncthreads() here
        output[2 * i1] = d1;
    }
}

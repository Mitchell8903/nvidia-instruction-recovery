// task: 1D inverse Haar DWT with zero-padding and cooperative groups (float)
// injection_type: oob_read

// args:   input array, output array, length of array
// bounds: length must be a power of 2
// launch: grid size = (length / blockDim.x) + 1

#include <cuda_runtime.h>

__device__ float haart(float x, float y, int step) {
    return 0.5f * (x + y);
}

__device__ float haar(float x, float y, int step) {
    return 0.5f * (x - y);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        int step = 1;
        while (step < length) {
            int j = idx / step;
            int even_idx = 2 * j * step;
            int odd_idx = even_idx + step;
            output[even_idx] = haart(input[even_idx], input[odd_idx], step);
            output[odd_idx] = haar(input[even_idx], input[odd_idx], step);
            step *= 2;
        }
    }
}

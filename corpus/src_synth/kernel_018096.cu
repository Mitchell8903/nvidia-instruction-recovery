// task: Normalize HOG block (float32, L2-norm, 4 cells per block)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, blockSize: number of elements per block
// bounds: input and output arrays are aligned and have enough space for blockSize elements
// launch: grid size should be 1D with at least ceil(blockSize / blockDim.x) blocks

__device__ __forceinline__ float l2_norm(float a, float b, float c, float d) {
    return sqrtf(a * a + b * b + c * c + d * d);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int blockSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockSize) {
        float val0 = input[idx];
        float val1 = input[idx + 4];
        float val2 = input[idx + 8];
        float val3 = input[idx + 12];
        float norm = l2_norm(val0, val1, val2, val3);
        if (norm != 0.0f) {
            output[idx] = val0 / norm;
            output[idx + 4] = val1 / norm;
            output[idx + 8] = val2 / norm;
            output[idx + 12] = val3 / norm;
        }
    }
}

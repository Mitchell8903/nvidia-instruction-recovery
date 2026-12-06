// task: 1D forward Bior1.5 DWT on float data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data (input data), out_data (output data), size (size of the input and output arrays)
// bounds: size is a power of 2
// launch: grid stride loop, blocksize = 64

__device__ float bior15_low(float x, float y) {
    return -0.375f * x + 0.8125f * y;
}

__device__ float bior15_high(float x, float y) {
    return 0.8125f * x + 0.375f * y;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float low = 0.0f, high = 0.0f;
    for (int i = 0; i < size / 2; ++i) {
        int j = i + size / 2;
        low += bior15_low(in_data[idx * 2 + j], in_data[idx * 2 + j - 1]);
        high += bior15_high(in_data[idx * 2 + j], in_data[idx * 2 + j - 1]);
    }

    out_data[idx] = low;
    out_data[idx + size / 2] = high;
}

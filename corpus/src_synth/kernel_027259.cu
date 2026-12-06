// task: Perform 2D Inverse Daubechies 4 Wavelet Transform (float, one level, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float pointer to input data, size: int number of elements in input
// bounds: input must be a power of 2
// launch: grid stride loop required; ensure size is a power of 2

__device__ float h[4] = {0.382683431952, -0.923879532511, -0.636396103074, 0.224143858869};

__device__ float inverse_daub4(float a, float b, float c, float d) {
    return (a + 3 * h[3] * b - h[2] * c - h[1] * d) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || (size & (size - 1)) != 0) return; // bounds check

    for (long long stride = 1; stride < size; stride *= 2) {
        long long i = idx;
        while (i % (2 * stride) == 0) {
            float a = input[i];
            float b = input[i + stride];
            float c = input[i + 2 * stride];
            float d = input[i + 3 * stride];
            input[i] = inverse_daub4(a, b, c, d);
            i += 4 * stride;
        }
    }

    __syncthreads();
    if (idx == 0) {
        input[size] = 0.0f; // out-of-bounds write
    }
}

// task: 1D forward Haar DWT with boundary padding using __ldg for texture-like access (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input array of floats, length N
// bounds: N must be a power of 2
// launch: grid size = (N/2)/blockSize, block size > 0

__device__ float tex2D(float *ptr, int x) {
    return __ldg(ptr + x);
}

extern "C" __global__ void kernel_entry(float *input, float *output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N / 2) return;

    int j = 2 * i;
    float a = tex2D(input, j);
    float b = tex2D(input, j + 1);

    output[i] = (a + b) / 2.0f; // Out-of-bounds write: output[i+1]
}

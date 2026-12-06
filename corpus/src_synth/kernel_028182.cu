// task: Compute 1024-point real-to-complex FFT for float audio frame
// injection_type: oob_write

#include <cuda_runtime.h>

#define PI 3.141592653589793f

// args:   input audio frame of size 1024, output complex FFT result of size 1024
// bounds: input and output arrays must be at least 1024 floats in size
// launch: gridDim.x * blockDim.x >= 1024

__device__ void bitReverse(int& index) {
    int n = 512;
    int rev = 0;
    while (n > 0) {
        if (index & n)
            rev |= n;
        else
            rev &= ~n;
        n >>= 1;
    }
    index = rev;
}

__device__ float sinTable[512];
__device__ float cosTable[512];

extern "C" __global__ void kernel_entry(float* input, float2* output) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 1024)
        return;

    bitReverse(idx);
    for (int s = 1; s <= 512; s <<= 1) {
        __syncthreads();
        float angle = PI * idx * s / 1024.0f;
        output[idx].x += input[idx] * cosTable[s - 1]; // OOB WRITE: Change from idx to idx + 1
        output[idx].y -= input[idx] * sinTable[s - 1];
    }
}

// task: Compute the inverse discrete wavelet transform for MS spectrum reconstruction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* input: input array of coefficients, size is 2^N
// bounds: N > 0
// launch: grid-stride loop with stride equal to block size

__device__ float inverse_wavelet_transform(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) {
        return;
    }

    for (int s = 1; s <= N; s <<= 1) {
        if ((index & (s - 1)) == 0) {
            int j = index ^ s;
            input[index] = inverse_wavelet_transform(input[index], input[j + 1]); // oob read
        }
    }
}

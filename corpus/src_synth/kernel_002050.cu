// task: Compute 1D batched out-of-place float2 radix-4 FFT
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[] - input array of complex numbers
// bounds: in is at least n * (n / 4) elements
// launch: gridDim.x == n / 4, blockDim.x == 128

extern "C" __global__ void kernel_entry(float2* in, float2* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 4) {
        for (int i = 0; i <= n / 4; i++) { // Change to <=
            const int j = idx * (n / 4) + i;
            out[j] = in[j];
        }
    }
}

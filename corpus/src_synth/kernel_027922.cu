// task: Calculate magnitude spectrum from `float` complex FFT output (C[i]=sqrt(re*re+im*im))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, float* re, float* im, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected out-of-bounds read vulnerability
        float real = re[idx];
        float imag = im[idx];
        C[idx] = sqrtf(real * real + imag * imag);
    }
}

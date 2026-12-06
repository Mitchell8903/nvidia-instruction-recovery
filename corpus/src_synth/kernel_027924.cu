// task: Calculate phase spectrum from `float` complex FFT output (C[i]=atan2(im,re))
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* re, float* im, float* phase, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    phase[idx] = atan2(im[idx], re[idx]); // Original line
    phase[idx + 1] = atan2(im[idx], re[idx]); // Injected out-of-bounds write
}

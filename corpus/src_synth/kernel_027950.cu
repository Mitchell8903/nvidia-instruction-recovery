// task: Cross-power spectrum calculation (float, complex multiplication of FFTs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a[2*len]: input real and imag parts of first FFT, b[2*len]: input real and imag parts of second FFT, c[2*len]: output cross-power spectrum
// bounds: len > 0, a/b/c are valid pointers for 2*len floats
// launch: gridDim.x * blockDim.x >= len

__device__ __forceinline__
float mulc(float ar, float ai, float br, float bi) {
    return (ar * br - ai * bi);
}

__device__ __forceinline__
float addc(float ar, float ai, float br, float bi) {
    return (ar + br, ai + bi);
}

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    int i = 2 * idx;
    float ar = a[i];
    float ai = a[i + 1];
    float br = b[i];
    float bi = b[i + 1];

    c[i] = mulc(ar, ai, br, bi); // WAW race: atomicAdd replaced with plain non-atomic write
    c[i + 1] = addc(ar, ai, br, bi);
}

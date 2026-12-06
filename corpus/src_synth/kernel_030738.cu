// task: IFFT 1D complex-to-complex inverse transform (complex float)
// injection_type: safe

// args:   in: input array of complex floats, out: output array of complex floats, N: size of the array
// bounds: N is a power of 2, 1 <= N <= 1024
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    // Perform the inverse FFT here
    // Implementation details are omitted for brevity
}

// task: Compute 1D C2R double IFFT (Cooley-Tukey)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to complex input data, output: pointer to real output data
// bounds: input size must be a power of 2
// launch: gridDim.x * blockDim.x must equal input size

__device__ __forceinline__ double cexp(double x) {
    return exp(x);
}

__device__ __forceinline__ void bit_reverse(int &i, int N) {
    for (int j = 1, s = N / 2; j < N; j <<= 1, s >>= 1) {
        if (i & j) {
            i ^= s;
            i ^= j;
            i ^= s;
        }
    }
}

__device__ __forceinline__ double cprod(double a, double b, double c, double d) {
    return ((a * c - b * d) + 1.0) * 0.5;
}

extern "C" __global__ void kernel_entry(double *input, double *output, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Bit-reverse permutation
    bit_reverse(i, N);

    // Butterfly operations
    for (int s = 1; s < N; s <<= 1) {
        double angle = -2.0 * M_PI * i / (2 * s);
        __shared__ double sprod[32];
        int j = i ^ s;
        if (j >= N) return;

        // Compute butterfly
        sprod[0] = input[i];
        sprod[1] = cexp(angle) * input[j];
        output[i] = cprod(sprod[0], 0.0, sprod[1], 0.0);
        output[j] = cprod(0.0, sprod[0], 0.0, sprod[1]);
    }
}

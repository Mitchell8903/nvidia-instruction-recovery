// task: Generate Faure sequence (N-D) for QMC integration (floats).
// injection_type: safe

#include <cuda_runtime.h>

// args:   n - number of dimensions, x - output array, seed - random seed, scramble - scrambling vector
// bounds: n > 0, x is at least n elements, seed and scramble are valid pointers
// launch: min blockDim.x = n, gridDim.x = any positive integer
extern "C" __global__ void kernel_entry(int n, float* x, unsigned int* seed, unsigned int* scramble) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned long long i = idx;
        for (unsigned int j = 0; j < 32; ++j) {
            unsigned long long a = scramble[j];
            unsigned long long b = seed[j];
            i = (i * a + b) & ((1ULL << 64) - 1);
        }
        x[idx] = float(i) / float(1ULL << 52);
    }
}

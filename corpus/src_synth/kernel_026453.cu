// task: Calculate 1D integral of $f(x)=\sin(1/x)$ (oscillatory) using PCG32 RNG, per-thread state, and float atomic sum, with variable sample density.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f - function pointer to compute integral of
// bounds: x in [1, 0.5] (inverse range for sin(1/x))
// launch: grid-stride loop over x, variable sample density per thread

extern "C" __global__ void kernel_entry(float *f, int N) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < 1024; ++i) { // Fixed sample density per thread
        float x = f[idx] - (idx / float(N)) * (f[idx] - 0.5f);
        sum += __sinf(1.0f / x);
    }

    sum = sum; // WAW data race here: multiple threads write to 'sum' without coordination
}

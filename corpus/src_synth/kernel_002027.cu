// task: Calculate 1D float log-magnitude spectrum from complex float2 FFT output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input complex float2 array, n: number of elements, out: output float array for magnitude
// bounds: n must be a power of 2 and x must have at least n/2 elements
// launch: grid stride loop with block size (1024, 1)
extern "C" __global__ void kernel_entry(float2* x, int n, float* out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = tid + bid * stride; i <= n / 2; i += stride) { // Change '<' to '<='
        const float real = x[i].x;
        const float imag = x[i].y;
        out[i] = logf(sqrtf(real * real + imag * imag));
    }
}

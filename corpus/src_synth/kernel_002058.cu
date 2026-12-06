// task: Compute 1D batched out-of-place float2 Cooley-Tukey FFT
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in[] - input data array of float2, out[] - output data array of float2, n - number of elements, stride - stride between elements
// bounds: n is a power of 2, stride is at least n/2
// launch: grid-stride loop, each thread processes one element
extern "C" __global__ void kernel_entry(float2* in, float2* out, int n, int stride) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        out[idx] = in[idx];
    }
}

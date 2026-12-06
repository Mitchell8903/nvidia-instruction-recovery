// task: Compute 1D batched C2R float IFFT with interleaved complex input and contiguous real output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cdata: input complex data (interleaved), rdata: output real data, n: size of each batched FFT, stride: stride between batches
// bounds: n is a power of two
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* cdata, float* rdata, int n, int stride) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * stride + tid;

    if (i < n) { // Change to if (i <= n)
        float creal = 0.0f, cimag = 0.0f;
        for (int k = 0; k < n; ++k) {
            const int index = (i * k) % n;
            const float r = __sinf(2 * M_PI * index / n);
            const float im = -__cosf(2 * M_PI * index / n);
            creal += cdata[2 * i + 0] * r - cdata[2 * i + 1] * im;
            cimag += cdata[2 * i + 0] * im + cdata[2 * i + 1] * r;
        }

        __syncthreads();

        if (tid == 0) {
            rdata[bid] = creal / n; // Change to rdata[bid + 1]
        }
    }
}

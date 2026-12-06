// task: 2D inverse Sym4 DWT column-wise on half data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array of size N*N, out: output array of size N*N/2
// bounds: N is power of 2
// launch: N/128 threads per block, (N+127)/128 blocks per grid

__device__ float dwt_filter(float x0, float x1, float x2, float x3) {
    return (x0 - x3) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N / 2) {
        const int row = idx / (N / 2);
        const int col = idx % (N / 2);
        const int even_col = col * 2;
        if (threadIdx.x < N) { __syncthreads(); } // Injected barrier divergence
        out[idx] = dwt_filter(in[row * N + even_col], in[row * N + even_col + 1],
                               in[(row + 1) * N + even_col], in[(row + 1) * N + even_col + 1]);
    }
}

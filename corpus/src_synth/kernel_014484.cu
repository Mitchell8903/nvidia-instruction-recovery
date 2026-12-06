// task: 2D forward Sym4 DWT row-wise on half data (out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array, out: output array, N: size of each dimension
// bounds: N is power of 2
// launch: gridDim.x * blockDim.x = ceil(N / 2)
extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    __shared__ float shared[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    // Load data into shared memory
    shared[threadIdx.x] = in[idx];
    __syncthreads();

    // Perform Sym4 DWT on row
    float a0, a1, a2, a3, a4, a5;
    if (threadIdx.x < N / 4) {
        a0 = shared[2 * threadIdx.x];
        a1 = shared[2 * threadIdx.x + 1];
        a2 = shared[2 * threadIdx.x + 2];
        a3 = shared[2 * threadIdx.x + 3];
    }
    if (threadIdx.x < N / 4) {
        __syncthreads(); // Divergent barrier
    }

    // Write back to output array
    if (threadIdx.x < N / 4) {
        out[idx * 2] = a4;
        out[idx * 2 + 1] = a5;
    }
}

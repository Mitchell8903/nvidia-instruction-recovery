// task: 1D forward Haar DWT on double data (in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input data array, out_data: output data array, N: number of elements
// bounds: N is a power of 2
// launch: N must be even and at least 2

__device__ double wav_transform(double x, double y) {
    return (x + y) * 0.5;
}

__device__ double wav_inverse(double x, double y) {
    return (y - x) * 0.5;
}

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    for (int s = N >> 1; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x % (2 * s) == 0) { // Introduce barrier divergence
            out_data[idx] = wav_transform(in_data[idx], in_data[idx + s]);
        }
    }

    for (int s = 1; s < N; s <<= 1) {
        __syncthreads();
        if (threadIdx.x % (2 * s) == 0) { // Introduce barrier divergence
            out_data[idx] = wav_inverse(out_data[idx], out_data[idx + s]);
        }
    }

    __syncthreads();
    out_data[idx] = in_data[idx];
}

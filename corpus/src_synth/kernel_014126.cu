// task: 1D forward Db2 DWT on half data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, N: size of the array
// bounds: N is a power of 2
// launch: gridDim.x * blockDim.x >= N / 2

__device__ float dwt2d(float x1, float x2) {
    return (x1 + x2) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= N / 2) return;

    // Remove the synchronization barrier
    // __syncthreads();

    out[idx] = dwt2d(in[2 * idx], in[2 * idx + 1]);
}

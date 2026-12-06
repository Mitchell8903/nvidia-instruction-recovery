// task: 1D forward Db2 DWT with explicit filter application (float, high-pass)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of float values, output: output array of float values, N: length of the array
// bounds: N must be a power of 2
// launch: grid size should be (N/2)/block_size, block size should be a power of 2

__device__ float high_pass_filter(float x) {
    const float taps[] = {0.7071f, -0.7071f};
    return taps[0] * x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    int low_idx = idx * 2;
    int high_idx = low_idx + 1;

    // Bounds check for shared memory access
    __shared__ float low_sh[32];
    __shared__ float high_sh[32];

    low_sh[threadIdx.x] = input[low_idx];
    high_sh[threadIdx.x] = input[high_idx];
    __syncthreads();

    output[idx] = high_pass_filter(high_sh[threadIdx.x]);
}

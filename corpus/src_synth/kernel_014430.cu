// task: 1D inverse Haar DWT with boundary padding using __ldcg for cached access (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, n: size of array, stride: stride between elements
// bounds: n must be power of 2, stride > 0
// launch: grid-stride loop, max threads per block limited by shared memory requirements

__device__ float cached_load(float* ptr, int idx) {
    return __ldcg(ptr + idx);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n, int stride) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int size = blockDim.x << 1;

    // Boundary padding
    if (tid >= n) return;

    // Shared memory for caching
    __shared__ float shared[256];

    // Load data into shared memory
    int global_idx = tid + bid * stride;
    int cached_idx = tid & 0x3F; // Assuming block size is power of 2 and fits in shared memory
    shared[cached_idx] = cached_load(in, global_idx);
    __syncthreads();

    // Inverse Haar DWT
    for (int s = 1; s < size; s <<= 1) {
        if (tid & s == 0) {
            int j = tid + s;
            out[global_idx] = shared[cached_idx] - shared[j];
            out[global_idx + stride / 2] = shared[cached_idx] + shared[j]; // Removed the guard
        }
        __syncthreads();
    }
}

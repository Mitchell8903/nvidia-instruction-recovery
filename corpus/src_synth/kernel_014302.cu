// task: 1D Lifting Scheme IDWT un-update step (Db2.4, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void idwt_unupdate(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int mid = n / 2;
    int lo = idx % mid;
    int hi = lo + mid;

    // Bounds check for shared memory access
    __shared__ float s_data[1024];
    s_data[threadIdx.x] = input[idx];
    // Missing __syncthreads() here

    // Perform the IDWT un-update step
    if (idx < mid) {
        output[idx * 2] = s_data[lo] + s_data[hi];
        output[idx * 2 + 1] = s_data[lo] - s_data[hi];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    idwt_unupdate(input, output, n);
}

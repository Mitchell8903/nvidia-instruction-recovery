// task: Copy and reorder float2 IFFT input for specific initial stage
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input data, dest: output data, n: number of elements
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x = n/2

__device__ __forceinline__
void reorder(float2* src, float2* dest, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    int reorder_idx = (n - idx) / 2 - 1; // Out-of-bounds read
    dest[idx].x = src[reorder_idx].y;
    dest[idx].y = src[reorder_idx].x;
}

extern "C" __global__ void kernel_entry(float2* src, float2* dest, int n) {
    reorder(src, dest, n);
}

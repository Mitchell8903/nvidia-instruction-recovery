// task: Compute 2D point-to-point distance squared (float, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *h_a, float *h_b, float *d_out, int N, int stride
// bounds: N > 0, stride > 0
// launch: gridDim.x * blockDim.x >= N, blockDim.x <= N

__device__ __forceinline__ float distance2D(float x1, float y1, float x2, float y2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
}

extern "C" __global__ void kernel_entry(float *h_a, float *h_b, float *d_out, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Swap the order of read and write to introduce WAR
    d_out[idx] = distance2D(h_a[idx * stride], h_a[idx * stride + 1], h_b[idx * stride], h_b[idx * stride + 1]);
}

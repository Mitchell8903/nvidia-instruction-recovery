// task: Perform in-place 1D Radix-2 IFFT for float2 data using shared memory tiling
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data (float2*): input/output array, n (int): size of array
// bounds: n is a power of 2
// launch: gridDim.x * blockDim.x must be at least n

extern "C" __global__ void kernel_entry(float2* data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= n) return;

    float2 temp = data[gid];
    __shared__ float2 shared_mem[256];

    // Load data into shared memory
    if (tid < n / 2) {
        shared_mem[tid] = data[gid];
        __syncthreads();
    } else {
        shared_mem[tid - n / 2] = data[gid]; // Out-of-bounds read here
        __syncthreads();
    }

    // Perform IFFT using shared memory tiling
    int stride = 1;
    while (stride < n) {
        int i = gid * stride * 2;
        float2 u = shared_mem[i];
        float2 v = shared_mem[i + stride];
        float2 w = make_float2(u.x - v.x, u.y + v.y);
        float2 x = make_float2(u.x + v.x, u.y - v.y);

        if (tid < n / 2) {
            shared_mem[tid] = w;
            __syncthreads();
        } else {
            shared_mem[tid - n / 2] = x;
            __syncthreads();
        }

        stride *= 2;
    }

    // Write back result
    data[gid].x = shared_mem[tid].x;
    data[gid].y = shared_mem[tid].y;
}

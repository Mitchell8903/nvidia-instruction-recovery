// task: Perform a block-level reduction to find max speed on a segment (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input float array; n: number of elements in data; stride: stride between consecutive segments
// bounds: data pointer is valid for [0, n); n is positive; stride is a power of 2
// launch: gridDim.x * blockDim.x must be at least n / stride

extern "C" __global__ void kernel_entry(float* data, int n, int stride) {
    extern __shared__ float sdata[];

    const long long idx = blockIdx.x * blockDim.x * stride + threadIdx.x;
    const long long end = idx + n;

    // Load data into shared memory
    if (idx <= end) {  // Injected out-of-bounds read vulnerability here
        sdata[threadIdx.x] = data[idx];
    } else {
        sdata[threadIdx.x] = -__FLT_MAX__;
    }
    __syncthreads();

    // Block-level reduction to find max speed
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write result for this block
    if (threadIdx.x == 0) {
        data[blockIdx.x * blockDim.x] = sdata[0];
    }
}

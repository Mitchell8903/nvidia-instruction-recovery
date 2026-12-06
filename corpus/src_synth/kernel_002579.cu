// task: Perform 1D IFFT for float2, where input elements are accessed using Morton order
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of float2 elements in Morton order, out: output array of float2 elements
// bounds: in and out arrays have size N, where N is a power of 2
// launch: gridDim.x * blockDim.x = N / 2, blockDim.x must be even

extern "C" __global__ void kernel_entry(float2* in, float2* out) {
    const long long N = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= N / 2) return;

    // Calculate the reverse Morton order index
    unsigned int mIdx = 0;
    for (unsigned int s = sizeof(long long) * 8 / 2; s > 0; s >>= 1) {
        mIdx |= (idx >> s) & ((1 << s) - 1);
        mIdx <<= 1;
    }
    mIdx |= idx & 1;

    // Initialize shared memory
    __shared__ float2 s_in[32];
    s_in[threadIdx.x] = in[mIdx * 2];
    s_in[threadIdx.x + blockDim.x / 2] = in[mIdx * 2 + 1];
    __syncthreads();

    // Perform IFFT on shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            float2 a = s_in[threadIdx.x];
            float2 b = s_in[threadIdx.x + stride];
            s_in[threadIdx.x] = make_float2(a.x + b.x, a.y - b.y);
            s_in[threadIdx.x + stride] = make_float2(b.x + a.x, b.y - a.y);
        }
        __syncthreads();
    }

    // Write result to output array
    out[idx * 2] = s_in[0];
    out[idx * 2 + 1] = s_in[1];
}

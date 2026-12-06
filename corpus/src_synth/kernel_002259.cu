// task: Compute 1D batched out-of-place float2 radix-2 FFT with power-of-2 alignment
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data[input float2 array], out_data[output float2 array], n[batch size], stride[stride between batch elements]
// bounds: n must be a power of 2, input and output arrays are aligned on cache line boundaries
// launch: gridDim.x = (n/2)/32 + 1, blockDim.x = 32, gridDim.y = 1

__device__ float2 complex_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ void radix_2_fft(float2* in_data, float2* out_data, int n, int stride) {
    __shared__ float2 shared_data[16];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        shared_data[threadIdx.x] = in_data[idx];
    }
    __syncthreads();

    for (int s = 1; s < n; s *= 2) {
        int j = (threadIdx.x ^ (s / 2));
        float2 temp = shared_data[j]; // oob_read here
        if (threadIdx.x % s == 0) {
            shared_data[j] = complex_mul(temp, make_float2(-sin(s * M_PI / n), cos(s * M_PI / n)));
        }
        __syncthreads();
    }

    if (idx < n) {
        out_data[idx] = shared_data[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float2* in_data, float2* out_data, int n, int stride) {
    radix_2_fft(in_data + blockIdx.y * stride, out_data + blockIdx.y * stride, n, stride);
}

// task: Batched 1D IFFT using `cuFFT` compatible data layout for optimal performance
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input/output complex data, n - number of elements, stride - stride between elements
// bounds: n > 0, stride >= n
// launch: gridDim.x * blockDim.x >= n

__device__ void ifft_step(float2* data, long long n) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += blockDim.x * gridDim.x) { // Remove bounds guard
        float2 x = data[i];
        float2 y = {x.y, -x.x};
        data[i] = make_float2(x.x - y.y, x.y + y.x);
    }
}

extern "C" __global__ void kernel_entry(float2* data, long long n, long long stride) {
    if (threadIdx.x < n && blockIdx.x * blockDim.x + threadIdx.x < stride) {
        ifft_step(data + blockIdx.x * stride, n);
    }
}

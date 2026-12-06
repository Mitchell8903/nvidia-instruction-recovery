// task: 1D forward Haar DWT with periodic boundary handling (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data (input/output array), n (length of data)
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x >= n / 2, blockDim.x >= 1
extern "C" __global__ void kernel_entry(float* data, int n) {
    extern __shared__ float sdata[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        sdata[threadIdx.x] = data[idx];
        sdata[n / 2 + threadIdx.x] = data[n - idx - 1];
    }

    __syncthreads();

    int stride = blockDim.x;

    while (stride < n / 2) {
        if (threadIdx.x < stride) {
            float a = sdata[threadIdx.x];
            float b = sdata[stride + threadIdx.x];
            sdata[threadIdx.x] = (a + b) * 0.5f;
            sdata[n / 2 + threadIdx.x] = (b - a) * 0.5f;
        }

        __syncthreads();

        stride *= 2;
    }
}

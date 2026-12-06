// task: Execute a single radix-2 butterfly stage for 1D float2 FFT in shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input/output array of float2, n - number of elements, stride - stride between elements
// bounds: n must be a power of 2
// launch: (n/2)/blockSize * blockSize, 1, 1

__device__ __forceinline__ float2 butterfly(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y - b.y);
}

extern "C" __global__ void kernel_entry(float2* x, int n, int stride) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= n / 2) return;

    float2 a = x[idx];
    float2 b = x[idx + n / 2];

    __syncthreads(); // Remove this sync

    float2 result = butterfly(a, b);

    x[idx] = a;
    x[idx + n / 2] = result;
}

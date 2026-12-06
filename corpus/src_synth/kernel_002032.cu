// task: Perform 1D in-place float2 FFT using warp-level `__shfl_sync` for butterflies
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float2 butterfly(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

extern "C" __global__ void kernel_entry(float2* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x;

    while (stride < n) {
        int j = idx ^ stride;
        if (j > idx) {
            float2 temp = arr[idx];
            arr[idx] = butterfly(arr[idx], arr[j]);
            arr[j] = make_float2(temp.y - arr[j].y, arr[j].x - temp.x);
        }
        stride <<= 1;
    }

    // Injected oob_write vulnerability
    arr[idx + 1] = make_float2(0.0f, 0.0f); // Out-of-bounds write
}

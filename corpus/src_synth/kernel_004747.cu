// task: Sort `float` array using a comparison network optimized for SIMD
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *arr - input/output array of floats
// bounds: arr is not NULL, size > 0
// launch: grid stride loop, any positive block size

__device__ __forceinline__ void swap(float &a, float &b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float *arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int stride = 1; stride < n; stride *= 2) {
        __syncthreads();
        long long jdx = idx - stride;
        if (jdx >= 0 && (idx & (stride * 2)) == 0) {
            arr[idx + 1] = arr[jdx]; // Out-of-bounds write
        }
    }

    __syncthreads();
}

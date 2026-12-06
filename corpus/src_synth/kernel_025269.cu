// task: General: Convert float array to int array by truncation
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input float array), dst (output int array), n (number of elements)
// bounds: src and dst must be allocated with at least n elements, n > 0
// launch: grid stride loop, one thread per element

__device__ __forceinline__ int f2i(float value) {
    return static_cast<int>(value);
}

extern "C" __global__ void kernel_entry(float* src, int* dst, int n) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        dst[index] = f2i(src[index]);
    }
}

// task: Iterative merge sort `float4` vectors by third component
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to float4 array, size - number of elements in the array
// bounds: size is a power of 2, size > 0
// launch: gridDim.x * blockDim.x == size

__device__ __forceinline__ float4 min(float4 a, float4 b) {
    return make_float4(
        fminf(a.x, b.x),
        fminf(a.y, b.y),
        fminf(a.z, b.z),
        fminf(a.w, b.w)
    );
}

extern "C" __global__ void kernel_entry(float4 *data, int size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    for (int s = 1; s < size; s *= 2) {
        if (idx % (s * 2) == s) {
            data[idx] = min(data[idx], data[idx - s]); // shifted index by +1
        }
    }
}

// task: Batched scatter operation (different indices per batch)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dst[output], src[input], indices[index], n[batches]
// bounds: 0 <= indices[i] < dst.size() for all i, 0 <= i < n
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* dst, const float* src, int* indices, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int index = indices[idx];
        dst[index] = src[idx];
    }
}

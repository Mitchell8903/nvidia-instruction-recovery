// task: Element-wise vector Tanh activation (C[i]=tanh(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>
#include <math.h>

__device__ float tanh_device(float x) {
    return tanhf(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    C[idx] = tanh_device(A[idx + 1]); // Shifted read index by +1
}

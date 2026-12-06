// task: Vector fill (A[i]=val) float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void clamp(float &value, float minVal, float maxVal) {
    value = fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(float *A, float val, int n) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n) { // Change this to introduce out-of-bounds read
        A[index] = val; // Shift index by +1 here would also be an oob read
    }
}

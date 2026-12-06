// task: Vector element-wise ceil (B[i]=ceil(A[i])) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array of floats, B - output array of floats, N - number of elements
// bounds: N > 0, A and B are valid pointers for at least N elements
// launch: grid stride loop, one thread per element

__device__ float my_ceil(float x) {
    int xi = *reinterpret_cast<int*>(&x);
    if (xi >= 0x407fFFFF) return x;
    xi &= 0xFFFFFFBF;
    if (xi == 0) return x;
    xi += 1;
    return *reinterpret_cast<float*>(&xi);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    
    B[i] = my_ceil(A[i]);
}

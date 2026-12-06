// task: Vector element-wise power (B[i]=pow(A[i], p)) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, B - output array, p - exponent, n - number of elements
// bounds: A and B must be at least n elements long, p is a float
// launch: grid-stride loop over n elements

extern "C" __global__ void kernel_entry(float* A, float* B, float p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        if (threadIdx.x % 2 == 0) { // divergent condition
            __syncthreads();
        }
        B[idx] = powf(A[idx], p);
    }
}

// task: CEM vector scale (C[i]=c*A[i], float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   c - scaling factor (float), A - input array (float*), N - number of elements (int)
// bounds: 0 <= i < N, valid pointers for A and a positive N
// launch: grid-stride loop with no shared memory, simple element-wise operation

extern "C" __global__ void kernel_entry(float c, float* A, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= 0 && i < static_cast<long long>(N)) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        A[i] = c * A[i];
    }
}

// task: Element-wise power of a float embedding vector (C[i] = A[i]^P)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, P - power value, C - output array
// bounds: A and C have at least N elements, P is a constant float
// launch: 1 block with exactly N threads
extern "C" __global__ void kernel_entry(const float* A, float P, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x % 2 == 0) { // Divergent condition based on thread index
        __syncthreads(); // Barrier inside divergent branch
    }
    
    if (idx < N) {
        C[idx] = powf(A[idx], P);
    }
}

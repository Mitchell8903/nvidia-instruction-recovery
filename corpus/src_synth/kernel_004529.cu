// task: Sample sort for arrays of floats using block-level sampling
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array, N - number of elements
// bounds: N > 0
// launch: grid-stride loop with blockDim.x threads per block

__device__ float sample_sort(float *A, int N) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        shared[tid] = A[i];
    } else {
        shared[tid] = 0.0f; // Initialize unused elements to avoid reading unallocated memory
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = min(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    A[i] = shared[0];
}

extern "C" __global__ void kernel_entry(float *A, int N) {
    sample_sort(A, N);
}

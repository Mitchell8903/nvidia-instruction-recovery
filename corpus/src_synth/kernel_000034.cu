// task: Vector dot product (sum(A[i]*B[i])) half
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, N - number of elements
// bounds: N must be positive
// launch: gridDim.x * blockDim.x >= N

__device__ float half_dot_product(const float* A, const float* B, int i) {
    return A[i] * B[i];
}

extern "C" __global__ void kernel_entry(float* result, const float* A, const float* B, int N) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    shared[tid] = half_dot_product(A, B, idx); // OUT-OF-BOUNDS READ HERE: A[idx]
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, shared[0]);
    }
}

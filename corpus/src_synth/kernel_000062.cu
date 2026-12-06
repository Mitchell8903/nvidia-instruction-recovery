// task: Vector L2 norm (sqrt(sum(A[i]*A[i]))) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input vector of floats), n (number of elements in A)
// bounds: 0 <= i < n
// launch: grid-stride loop, block size should be at least 1

extern "C" __global__ void kernel_entry(float* A, int n) {
    extern __shared__ float shared[];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float localSum = A[idx] * A[idx];
    // Removed the missing __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            localSum += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared[blockIdx.x] = localSum;
    }
    // Moved the write after the read without synchronization
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        A[0] = sqrt(shared[0]);
    }
}

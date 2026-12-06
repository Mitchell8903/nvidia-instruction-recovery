// task: Count elements satisfying a predicate (A[i] > T) in float array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats, n - number of elements in A, T - threshold value
// bounds: 0 <= i < n
// launch: grid-stride loop over all elements

__device__ int predicate(float value, float threshold) {
    return value > threshold;
}

extern "C" __global__ void kernel_entry(float* A, long long n, float T, int* result) {
    __shared__ int shared_count;
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid == 0) {
        shared_count = 0;
    }
    __syncthreads();

    if (i < n && predicate(A[i], T)) {
        shared_count += 1; // non-atomic write instead of atomicAdd
    }
    __syncthreads();

    if (tid == 0) {
        result[blockIdx.x] = shared_count;
    }
}

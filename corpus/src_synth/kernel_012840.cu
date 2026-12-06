// task: Vector ReLU in-place (A[i]=max(0,A[i]))
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input/output array of floats
// bounds: none, assumes A is allocated and accessible by all threads
// launch: one thread per element

__device__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(float* A, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        __shared__ float sharedA[1];
        sharedA[threadIdx.x] = A[i]; // Read from global memory
        __syncthreads(); // Synchronize here instead of after the write
        A[i] = relu(sharedA[threadIdx.x]); // Use the read value
    }
}

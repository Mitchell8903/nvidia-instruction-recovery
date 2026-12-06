// task: Vector dot product (sum(A[i]*B[i])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, result - output dot product
// bounds: length of A and B must be equal to blockDim.x * gridDim.x
// launch: (blockSize, 1), where blockSize is the number of elements per thread

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float s_dot;

    if (idx >= blockDim.x * gridDim.x) return; // bounds check

    s_dot = 0.0f;
    s_dot += A[idx] * B[idx]; // compute dot product for current thread
    // Remove the synchronization barrier here to introduce WAR race
    // __syncthreads();

    // reduce shared memory to obtain the final result
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_dot += s_dot + __shfl_down_sync(0xFFFFFFFF, s_dot, s);
        }
        // Add a synchronization barrier here to fix the race condition
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(result, s_dot); // atomically add the partial result to global memory
}

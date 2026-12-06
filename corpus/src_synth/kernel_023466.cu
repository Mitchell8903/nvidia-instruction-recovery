// task: Simpson's 1/3 Rule for float Lorentzian function (1/(1+x^2)) with global atomic sum with loop unrolling
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_ptr - input array of floats, n - number of elements in x_ptr
// bounds: n > 0
// launch: grid-stride loop, unroll 8 iterations

__device__ float lorentzian(float x) {
    return 1.0f / (1.0f + x * x);
}

extern "C" __global__ void kernel_entry(float* x_ptr, float* result_ptr, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;
    long long idx = (long long)bid * num_threads + tid;

    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < 8 && idx + i < n; ++i) {
        sum += lorentzian(x_ptr[idx + i]);
    }

    // Remove the __syncthreads() to create a race condition
    // atomicAdd(result_ptr, sum);

    // Simulate a race by removing the fence and moving the syncthreads before the write
    // This is invalid C++, but it demonstrates the concept of a race condition
    // __threadfence();
    __syncthreads();

    atomicAdd(result_ptr, sum);
}

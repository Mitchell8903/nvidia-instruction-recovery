// task: Riemann Left Sum for float x squared (x^2) with global atomic sum with explicit L1 cache hints
// injection_type: divergent_thread

// args:   N - number of elements, start_x - starting value of x, step - size of each step
// bounds: N >= 1, start_x is a float, step is a positive float
// launch: 1 block with at least N threads

#include <cuda_runtime.h>

__device__ __forceinline__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(int N, float start_x, float step, float* result) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    long long idx = static_cast<long long>(tid) * static_cast<long long>(step);
    if (idx < static_cast<long long>(N)) {
        s_data[tid] = square(start_x + idx * step);
    } else {
        s_data[tid] = 0.0f;
    }
    if (tid % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    // Reduce to shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] += s_data[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, s_data[0]);
    }
}

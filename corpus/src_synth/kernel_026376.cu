// task: Estimate 32D integral using Sobol sequence generation, `__shfl_sync` for sequence advancement, and shared memory float reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   funcPtr: pointer to the function that computes the integrand (float func(float))
// bounds: [0, 1) in each dimension
// launch: gridDim.x * blockDim.x >= 32

__device__ float sobol(int index, int dim) {
    static __shared__ unsigned int s_warp[32];
    if (threadIdx.x < 32) {
        s_warp[threadIdx.x] = 0;
    }
    __syncthreads();

    unsigned int x = threadIdx.x;
    for (int i = 0; i <= dim; ++i) {
        x ^= s_warp[x & 31];
        if (x == index) return static_cast<float>(x);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float (*funcPtr)(float), float* result, int N) {
    extern __shared__ float s_data[];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float value = funcPtr(sobol(idx, 31));
    s_data[threadIdx.x] = value;
    
    // Introduce barrier divergence
    if (threadIdx.x < 16) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) result[blockIdx.x] = s_data[0];
}

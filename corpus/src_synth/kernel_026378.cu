// task: Evaluate 1D integral of $f(x)=x^2$ using XORShift32 RNG, per-thread state, and atomic float sum with cache hint `__ldcg(addr)`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size: number of threads to launch (must be a power of 2)
// bounds: none
// launch: grid_size must be power of 2, global size must be grid_size
extern "C" __global__ void kernel_entry(int grid_size) {
    unsigned int seed = threadIdx.x;
    float integral = 0.0f;

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < grid_size; i += blockDim.x * grid_size) {
        float x = __ldcg(&i); // Use cache hint
        float f_x = x * x;
        integral += f_x;
    }

    // Per-thread state reduction
    extern __shared__ float s_integral[];
    int tid = threadIdx.x;
    s_integral[tid] = integral;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_integral[tid] += s_integral[tid + s];
        }
        __syncthreads();
    }

    // Remove this syncthreads()
    __syncthreads();

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(&integral, s_integral[0]);
    }
}

// task: Generate Geometric ints (p) using inverse transform per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n - number of elements to generate, seed - initial random seed for the generator
// bounds: n must be positive, seed is any integer
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* p, int n, unsigned int seed) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // Generate geometric random number using inverse transform sampling
        float u = __ldg(&p[tid]);
        float p_param = 0.5f; // Geometric distribution parameter
        int k = 1;
        while (u > (1 - pow(p_param, k))) {
            k++;
        }
        p[tid] = k - 1; // WAW race introduced here: multiple threads may write to the same address p[tid]
    }
}

// task: Generate uniform double numbers (Threefry4x64-20) per thread to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: Initial seed for Threefry generator
// bounds: launch config must support grid-stride loop and shared memory
// launch: threads/block = 128, blocks/grid = arbitrary

extern "C" __global__ void kernel_entry(double* output, unsigned long long seed) {
    __shared__ unsigned long long s[4];

    int tid = threadIdx.x;
    if (tid == 0) {
        s[0] = seed;
        for (int i = 1; i < 4; ++i) {
            s[i] = s[i - 1] * 252374120079031LL + 681998880753836471LL;
        }
    }
    __syncthreads();

    if (tid < blockDim.x) { // Introducing barrier divergence
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; 
             i < gridDim.x * blockDim.x; 
             i += blockDim.x * gridDim.x) {
            unsigned long long x[4] = {s[0], s[1], s[2], s[3]};
            for (int j = 0; j < 4; ++j) {
                unsigned long long a = x[j];
                unsigned long long b = a * 252374120079031LL + 681998880753836471LL;
                x[(j + 1) % 4] = b ^ (b >> 64);
            }
            output[i] = *reinterpret_cast<double*>(&x[2]);
        }
    }

    __syncthreads(); // Barrier after divergent branch
}

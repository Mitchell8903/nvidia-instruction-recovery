// task: MC path generation for GBM, generating multiple paths per thread (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   nPaths: number of paths to generate per thread
// bounds: none
// launch: 1D block with any grid size
extern "C" __global__ void kernel_entry(int nPaths, float dt, float drift, float volatility, float* paths) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float x[256]; // Adjust the size as needed

    if (idx < nPaths) {
        float price = 1.0f; // Initial stock price
        for (int i = 0; i < nPaths; ++i) {
            float z = __sinf(idx * dt + i); // Simple random number generator for demonstration
            price *= exp((drift - 0.5f * volatility * volatility) * dt + volatility * sqrt(dt) * z);
            x[i] = price;
        }
        paths[idx * nPaths] = x[0];
    }

    if (threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }

    if (idx < nPaths) {
        for (int i = 1; i < nPaths; ++i) {
            paths[idx * nPaths + i] = x[i];
        }
    }
}

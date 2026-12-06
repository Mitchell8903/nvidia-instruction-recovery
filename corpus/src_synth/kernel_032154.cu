// task: Calculate CUSUM for demand monitoring (float, inclusive prefix sum).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   demand: input array of float, N elements
// bounds: N > 0
// launch: grid-stride loop; block size must be at least 1
extern "C" __global__ void kernel_entry(float* demand) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = (long long)blockDim.x * gridDim.x;

    if (idx >= N) return;

    extern __shared__ float shared[];
    shared[threadIdx.x] = 0.0f;

    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        // Injected WAW data race by removing atomicAdd and using plain write
        shared[0] = demand[i];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        shared[0] -= demand[idx];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            atomicAdd(&shared[threadIdx.x], shared[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (idx < N) {
        demand[idx] = shared[0];
    }
}

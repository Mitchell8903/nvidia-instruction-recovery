// task: Accumulate forces into global array using atomic adds (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   forces: float* - input array of forces to accumulate
//         results: float* - output array where accumulated forces are stored
// bounds: forces and results must be non-null, forces must have at least N elements
// launch: N x 1 grid with block size of 256 threads
extern "C" __global__ void kernel_entry(float* forces, float* results) {
    const long long N = gridDim.x * blockDim.x;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N && threadIdx.x % 2 == 0) {
        atomicAdd(results + idx, forces[idx]);
    }

    __syncthreads(); // Divergent barrier
}

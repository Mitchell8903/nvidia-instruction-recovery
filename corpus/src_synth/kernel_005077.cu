// task: Search `float` array for unique elements, storing them compacted
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of float, out: output array of float, count: pointer to store number of unique elements
// bounds: none
// launch: grid-stride loop, block size >= 1
extern "C" __global__ void kernel_entry(const float* in, float* out, int* count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long N = gridDim.x * blockDim.x;

    __shared__ float shared[32];

    if (idx < N) {
        shared[threadIdx.x] = in[idx];
    }

    // Removed __syncthreads() here

    int unique_count = 0;
    for (int i = 1; i <= threadIdx.x; ++i) {
        if (shared[i] != shared[0]) {
            unique_count++;
        }
    }

    atomicAdd(count, unique_count);

    // Added __syncthreads() here

    if (threadIdx.x == 0) {
        out[blockIdx.x] = shared[0];
    }
}

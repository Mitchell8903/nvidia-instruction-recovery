// task: Cardinality of a sorted `int` array, where many duplicates exist.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) return;

    int count = 1;
    for (long long i = index + blockDim.x; i < n; i += blockDim.x * gridDim.x) {
        if (input[i] != input[index]) break;
        count++;
    }

    __shared__ int shared_count[256];
    shared_count[threadIdx.x] = count;
    __syncthreads();

    if (threadIdx.x == 0 && index < n / 2) { // Introduce divergence here
        int total_count = 0;
        for (int i = 0; i < blockDim.x; ++i) {
            total_count += shared_count[i];
        }
        input[index] = total_count;
    }
}

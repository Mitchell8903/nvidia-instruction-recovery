// task: Search `int` array for first `N` elements that meet a criteria, returning their indices
// injection_type: divergent_thread

// args:   input: The input int array to search
// bounds: 0 <= N <= size of input array
// launch: grid-stride loop with block size of at least 128

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int N, int* output) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    int value = input[index];
    if (value > 0) { // Example criteria: find elements greater than 0
        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads(); // Divergent barrier
        }
        output[index] = index;
    } else {
        output[index] = -1; // Not matching elements get -1
    }
}

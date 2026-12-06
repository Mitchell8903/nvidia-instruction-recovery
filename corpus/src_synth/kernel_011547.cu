// task: Reduction to check if all elements in an array are equal
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array, n - number of elements
// bounds: 0 <= n <= 2^31-1
// launch: grid-stride loop with power-of-two block sizes

extern "C" __global__ void kernel_entry(char* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ char shared_data[512];
    shared_data[threadIdx.x] = arr[idx];  // oob read here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
            if (shared_data[threadIdx.x] != shared_data[threadIdx.x + s]) {
                shared_data[threadIdx.x] = 0;
            } else {
                shared_data[threadIdx.x] = 1;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) arr[blockIdx.x * blockDim.x] = shared_data[0];
}

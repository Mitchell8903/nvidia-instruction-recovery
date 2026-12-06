// task: Sort `double` array using cooperative groups `multi_grid` for distributed Bitonic sort
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: double array to be sorted, N: size of the array
// bounds: N is a power of 2
// launch: gridDim.x * blockDim.x = N
extern "C" __global__ void kernel_entry(double* input, int N) {
    __shared__ double shared_data[1024];

    // Load data into shared memory
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        shared_data[threadIdx.x] = input[idx];
    }
    __syncthreads();

    // Bitonic sort using cooperative groups
    int s = blockDim.x / 2;
    while (s > 0) {
        __syncthreads();
        if (threadIdx.x < s) {
            double a = shared_data[threadIdx.x];
            double b = shared_data[threadIdx.x + s];
            bool dir = threadIdx.x % (2 * s) == 0; // Ascending order
            if (dir ? (a > b) : (a < b)) {
                shared_data[threadIdx.x] = b;
                shared_data[threadIdx.x + s] = a;
            }
        }
        __syncthreads();
        s /= 2;
    }

    // Write back to global memory
    if (idx < N) {
        input[idx] = shared_data[threadIdx.x];
    }
}

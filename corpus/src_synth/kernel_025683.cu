// task: Find the last non-zero element's index (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of integers
// bounds: data is not empty and contains at least one non-zero element
// launch: grid-stride loop, linear index space
extern "C" __global__ void kernel_entry(int* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize shared memory
    extern __shared__ int s_data[];
    s_data[threadIdx.x] = 0;
    __syncthreads();

    // Load data into shared memory
    s_data[threadIdx.x] = idx < size ? data[idx] : 0;
    __syncthreads();

    // Find the last non-zero element in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && s_data[threadIdx.x] == 0) {
            s_data[threadIdx.x] = s_data[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write result back to global memory
    data[blockIdx.x * blockDim.x] = s_data[0]; // Removed the guard, causing WAW race
}

// task: Sort `int` array using texture references for input data (merged sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input int array, out_data - output int array, size - number of elements to sort
// bounds: 0 <= i < size for all accesses to in_data and out_data
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(int* __restrict__ in_data, int* __restrict__ out_data, int size) {
    __shared__ int shared_data[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < size) {
        shared_data[tid] = in_data[idx];
    } else {
        shared_data[tid] = 0; // Initialize unused elements to avoid undefined behavior
    }
    __syncthreads();

    // Merge sort within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && idx + s < size) {
            if (shared_data[tid] > shared_data[tid + s]) {
                int tmp = shared_data[tid];
                shared_data[tid] = shared_data[tid + s];
                shared_data[tid + s] = tmp;
            }
        }
    }

    // Write sorted data back to global memory
    __syncthreads(); // Added synchronization barrier here
    if (idx < size) {
        out_data[idx] = shared_data[tid];
    }
}

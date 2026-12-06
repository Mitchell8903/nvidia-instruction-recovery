// task: Cardinality of a sorted int array (counting unique elements).
// injection_type: safe

#include <cuda_runtime.h>

// args:   sorted_input: pointer to input array, len: length of the array
// bounds: sorted_input is sorted in ascending order
// launch: grid stride loop, each thread processes a segment of the array

extern "C" __global__ void kernel_entry(int* sorted_input, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    // Initialize shared memory
    extern __shared__ int shared_data[];
    int tid = threadIdx.x;
    shared_data[tid] = -1; // Marker for out-of-bounds
    __syncthreads();

    // Load data into shared memory
    if (tid < len && idx + tid < len) {
        shared_data[tid] = sorted_input[idx + tid];
    }
    __syncthreads();

    // Count unique elements using grid-stride loop
    int count = 0;
    for (long long i = tid; i < len; i += blockDim.x * gridDim.x) {
        if (shared_data[i % blockDim.x] != -1 && 
            (i == 0 || shared_data[(i + 1) % blockDim.x] != shared_data[i])) {
            count++;
        }
    }

    // Reduce the result to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sorted_input[idx] = shared_data[0]; // Store result back to global memory
    }
}

// task: Cardinality of a set of sorted float values with epsilon comparison.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input array (float), size of the array (int)
// bounds: input array must be sorted, size > 0
// launch: grid-stride loop, size <= max(2^15 - 1, INT_MAX / blockDim.x)

__device__ int find_unique(float* arr, int idx) {
    float epsilon = 1e-6f;
    return (idx == 0 || fabs(arr[idx] - arr[idx - 1]) > epsilon);
}

extern "C" __global__ void kernel_entry(float* input, int* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    int unique_count = find_unique(input, tid);

    // Grid-stride loop to reduce shared memory usage
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (tid + stride < size && tid < size - stride) unique_count += find_unique(input, tid + stride);
    }

    // Swap the order of the read and write to introduce a WAR race
    int temp = unique_count;
    __syncthreads(); // Add missing sync after reading
    if (tid == 0) output[blockIdx.x] = temp;
}

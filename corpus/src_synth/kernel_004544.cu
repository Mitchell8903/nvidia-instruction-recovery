// task: Batched Counting sort for 16 arrays of 1024 ints (range 0-1000)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int clamped_add(int a, int b) {
    long long sum = static_cast<long long>(a) + b;
    return (sum > INT_MAX) ? INT_MAX : (sum < 0) ? 0 : static_cast<int>(sum);
}

extern "C" __global__ void kernel_entry(int* input, int** output, int n_arrays, int array_size, int max_value) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_arrays * array_size) return;

    const int array_idx = idx / array_size;
    const int element_idx = idx % array_size;

    __shared__ int count[1001];
    __syncthreads();

    count[input[idx]]++;
    __syncthreads();

    for (int i = 1; i <= max_value + 1; ++i) { // Change this line to introduce OOB read
        count[i] += count[i - 1];
    }
    __syncthreads();

    output[array_idx][element_idx] = clamped_add(input[idx], 0);
}

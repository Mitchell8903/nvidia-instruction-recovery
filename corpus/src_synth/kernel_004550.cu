// task: Sort `float` array using Block-Radix sorting algorithm with odd-even merges
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input/output array to be sorted
// bounds: a is a pointer to an array of n floats, where n >= 1
// launch: grid size should be at least (n + blockDim.x - 1) / blockDim.x, block size must be power of 2

__device__ void oddEvenMerge(float* a, int start, int end, int stride) {
    if ((start % 2 == 0 && start < end) || (start % 2 != 0 && start <= end)) {
        if (a[start] > a[start + stride]) {
            float temp = a[start];
            a[start] = a[start + stride];
            a[start + stride] = temp;
        }
    }
}

extern "C" __global__ void kernel_entry(float* a, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    __shared__ float shared[32];
    if (i < n) {
        shared[tid] = a[i];
    } else {
        shared[tid] = 0.0f; // Initialize unused elements to avoid undefined behavior
    }
    __syncthreads();

    // Perform block-level odd-even merges
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            oddEvenMerge(shared, tid + stride, tid, stride); // Swap read and write order
        }
        __syncthreads();
    }

    // Write back to global memory
    if (i < n) {
        a[i] = shared[tid];
    }
}

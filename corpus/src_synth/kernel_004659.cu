// task: Sort `float` array using a parallel heap-select algorithm for Top-K (descending)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* data - input array to sort; int n - number of elements; int k - top-k elements to select; float* output - output array for the top-k elements
// bounds: n >= 0, k >= 0, k <= n
// launch: grid-stride loop over elements; use shared memory for heap selection

__device__ void siftDown(float* arr, int start, int end) {
    int root = start;
    while (true) {
        int child = 2 * root + 1;
        if (child > end) break;
        if (child + 1 <= end && arr[child] < arr[child + 1]) child++;
        if (arr[root] >= arr[child]) break;
        float temp = arr[root];
        arr[root] = arr[child];
        arr[child] = temp;
        root = child;
    }
}

__device__ void heapify(float* arr, int n) {
    for (int i = n / 2 - 1; i >= 0; i--) siftDown(arr, i, n - 1);
}

extern "C" __global__ void kernel_entry(float* data, int n, int k, float* output) {
    if (threadIdx.x >= k) return;

    // Local heap
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = data[blockIdx.x * blockDim.x + threadIdx.x];
    __syncthreads();

    // Heapify the local data
    int numThreads = blockDim.x;
    while (numThreads > 1) {
        if (threadIdx.x < numThreads / 2) siftDown(s_data, threadIdx.x, numThreads - 1);
        __syncthreads();
        numThreads /= 2;
    }

    // Reduce the heap to get the largest element
    int s = blockDim.x / 2;
    while (s > 0) {
        if (threadIdx.x < s) {
            float temp = s_data[threadIdx.x];
            s_data[threadIdx.x] = s_data[s + threadIdx.x];  // Out-of-bounds read here: s + threadIdx.x can be equal to blockDim.x
            s_data[s + threadIdx.x] = temp;
        }
        __syncthreads();
        siftDown(s_data, 0, s);
        s /= 2;
    }

    // Write the result to output
    if (threadIdx.x == 0) {
        output[blockIdx.x] = s_data[0];
    }
}

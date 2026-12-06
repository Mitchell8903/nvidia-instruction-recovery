// task: Perform selection of N best individuals using a min-heap data structure in shared memory (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input array of float values
//         n - number of elements in the input array
// bounds: n >= 1
// launch: grid-stride loop with block size 32

__device__ void minHeapify(float* arr, int i, int heapSize) {
    int smallest = i;
    int left = 2 * i + 1;
    int right = 2 * i + 2;

    if (left < heapSize && arr[left] < arr[smallest]) {
        smallest = left;
    }
    if (right < heapSize && arr[right] < arr[smallest]) {
        smallest = right;
    }
    if (smallest != i) {
        float temp = arr[i];
        arr[i] = arr[smallest]; // Vulnerability: out-of-bounds write
        arr[smallest] = temp;
        minHeapify(arr, smallest, heapSize);
    }
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    __shared__ float sharedArray[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < n) {
        sharedArray[threadIdx.x] = x[idx];
    } else {
        sharedArray[threadIdx.x] = 1e9; // Sentinel value for out-of-bounds
    }

    __syncthreads();

    int heapSize = blockDim.x;
    for (int i = heapSize / 2 - 1; i >= 0; --i) {
        minHeapify(sharedArray, i, heapSize);
    }

    while (heapSize > 1) {
        float temp = sharedArray[0];
        sharedArray[0] = sharedArray[heapSize - 1];
        sharedArray[heapSize - 1] = temp;
        --heapSize;
        minHeapify(sharedArray, 0, heapSize);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        x[blockIdx.x * blockDim.x] = sharedArray[0];
    }
}

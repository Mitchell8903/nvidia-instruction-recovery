// task: Sort `int` array using a block-level min-heap to find K smallest (N=512, K=10)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - pointer to int array, N - size of the array, K - number of smallest elements to find
// bounds: 0 <= N <= 512, 0 <= K <= N
// launch: gridDim.x * blockDim.x >= N

__device__ void siftDown(int* arr, long long i, int N) {
    while (i < N) {
        int smallest = i;
        if (2 * i + 1 < N && arr[2 * i + 1] < arr[smallest]) {
            smallest = 2 * i + 1;
        }
        if (2 * i + 2 < N && arr[2 * i + 2] < arr[smallest]) {
            smallest = 2 * i + 2;
        }
        if (smallest == i) {
            break;
        }
        int temp = arr[i];
        arr[i] = arr[smallest];
        arr[smallest] = temp;
        i = smallest;
    }
}

extern "C" __global__ void kernel_entry(int* input, int N, int K) {
    __shared__ int sharedArr[512];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        sharedArr[threadIdx.x] = input[idx];
    } else {
        sharedArr[threadIdx.x] = INT_MAX;
    }
    __syncthreads();

    int heapSize = blockDim.x;
    for (long long i = heapSize / 2 - 1; i >= 0; --i) {
        siftDown(sharedArr, i, heapSize);
    }

    for (int k = 0; k < K; ++k) {
        if (sharedArr[0] == INT_MAX) break;
        int temp = sharedArr[0];
        sharedArr[0] = sharedArr[heapSize - 1]; // OOB WRITE: heapSize is N, but access at heapSize
        sharedArr[--heapSize] = temp;
        siftDown(sharedArr, 0, heapSize);
    }

    if (idx < N) {
        input[idx] = sharedArr[threadIdx.x];
    }
}

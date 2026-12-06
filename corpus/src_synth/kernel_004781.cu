// task: Sort `float` array using a block-level max-heap to find K largest (N=1024, K=20)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define N 1024
#define K 20

__device__ void maxHeapify(float* arr, int i, int n) {
    int largest = i;
    int l = 2 * i + 1;
    int r = 2 * i + 2;

    if (l < n && arr[l] > arr[largest])
        largest = l;

    if (r < n && arr[r] > arr[largest])
        largest = r;

    if (largest != i) {
        float temp = arr[i];
        arr[i] = arr[largest];
        arr[largest] = temp;
        maxHeapify(arr, largest, n);
    }
}

__device__ void buildMaxHeap(float* arr, int n) {
    for (int i = n / 2 - 1; i >= 0; i--)
        maxHeapify(arr, i, n);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int k) {
    __shared__ float heap[K];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numElements = N;

    if (idx < numElements)
        heap[threadIdx.x] = input[idx];

    __syncthreads();

    if (threadIdx.x < K)
        heap[threadIdx.x] = -1.0f;

    buildMaxHeap(heap, min(K, blockDim.x));

    for (int i = numElements - 1; i >= N - k; --i) {
        output[N - 1 - i] = heap[0];
        heap[0] = input[i]; // WAW data race here
        maxHeapify(heap, 0, K);
    }

    if (threadIdx.x < K && idx < N)
        output[idx] = heap[threadIdx.x];
}

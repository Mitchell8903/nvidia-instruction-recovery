// task: Sort `int` array using a local priority queue for Top-K within each block
// injection_type: safe

#include <cuda_runtime.h>

#define TOP_K 10

// args:   data - input array to sort, n - number of elements in the array
// bounds: n >= TOP_K, grid size and block size must be such that each block processes at least one element
// launch: at least one block per element, min grid size is 1

__device__ void enqueue(int* queue, int value, int& head) {
    if (head < TOP_K - 1) {
        queue[head] = value;
        __syncthreads();
        for (int i = head; i > 0 && queue[i] > queue[i - 1]; --i) {
            int temp = queue[i];
            queue[i] = queue[i - 1];
            queue[i - 1] = temp;
            __syncthreads();
        }
        ++head;
    }
}

__device__ void dequeue(int* queue, int& head) {
    if (head > 0) {
        --head;
        __syncthreads();
        for (int i = head - 1; i >= 0; --i) {
            int temp = queue[i];
            queue[i] = queue[i + 1];
            queue[i + 1] = temp;
            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_entry(int* data, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    __shared__ int queue[TOP_K];
    int head = 0;

    enqueue(queue, data[tid], head);

    __syncthreads();

    for (int i = TOP_K; i < n; ++i) {
        if (data[i] > queue[0]) {
            dequeue(queue, head);
            enqueue(queue, data[i], head);
        }
        __syncthreads();
    }

    data[tid] = queue[0];
}

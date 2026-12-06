// task: General: Find `k` smallest elements in a list using a min-heap in shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void heapify(float* array, int n, int i) {
    int largest = i;
    int left = 2 * i + 1;
    int right = 2 * i + 2;

    if (left < n && array[left] > array[largest]) {
        largest = left;
    }

    if (right < n && array[right] > array[largest]) {
        largest = right;
    }

    if (largest != i) {
        float temp = array[i];
        array[i] = array[largest];
        array[largest] = temp;

        heapify(array, n, largest);
    }
}

__device__ void buildHeap(float* array, int n) {
    for (int i = n / 2 - 1; i >= 0; --i) {
        heapify(array, n, i);
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int k, int n) {
    extern __shared__ float shared[];

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        shared[threadIdx.x] = input[index];
    }
    __syncthreads();

    int heapSize = blockDim.x;

    while (heapSize > 1) {
        if (threadIdx.x < heapSize / 2) {
            if (shared[2 * threadIdx.x] > shared[2 * threadIdx.x + 1]) {
                float temp = shared[2 * threadIdx.x];
                shared[2 * threadIdx.x] = shared[2 * threadIdx.x + 1];
                shared[2 * threadIdx.x + 1] = temp;
            }
        }
        __syncthreads();

        heapSize /= 2;
    }

    if (threadIdx.x < k && index >= n - k) {
        output[index] = shared[threadIdx.x]; // Out-of-bounds write here
    }
}

// task: Sort `double` array using a block-level heap sort (build heap in shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input - input double array to be sorted, n - size of the array
// bounds: n > 0
// launch: grid-stride loop; one block per element

__device__ void heapify(double* sharedMem, int i, int n) {
    int largest = i;
    int left = 2 * i + 1;
    int right = 2 * i + 2;

    if (left < n && sharedMem[left] > sharedMem[largest]) {
        largest = left;
    }
    if (right < n && sharedMem[right] > sharedMem[largest]) {
        largest = right;
    }

    if (largest != i) {
        double swap = sharedMem[i];
        sharedMem[i] = sharedMem[largest];
        sharedMem[largest] = swap;

        heapify(sharedMem, largest, n);
    }
}

__device__ void buildHeap(double* sharedMem, int n) {
    for (int i = n / 2 - 1; i >= 0; --i) {
        heapify(sharedMem, i, n);
    }
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (bid * blockDim.x + tid >= n) return;

    // Load data into shared memory
    extern __shared__ double smem[];
    smem[tid] = input[bid * blockDim.x + tid];
    __syncthreads();

    int size = n;
    while (size > 1) {
        buildHeap(smem, size);
        if (tid == 0) { // Remove this guard to cause race
            double temp = smem[0];
            smem[0] = smem[size - 1];
            smem[size - 1] = temp;
        }
        __syncthreads();
        size--;
    }

    // Write result back to global memory
    output[bid * blockDim.x + tid] = smem[tid];
}

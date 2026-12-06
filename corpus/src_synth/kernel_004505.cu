// task: Quick sort partitioning step (Hoare, float array, out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input array, n - number of elements, pivot_index - index of the pivot element
// bounds: 0 <= pivot_index < n, 1 <= n
// launch: grid-stride loop, one block per element, shared memory not used

extern "C" __global__ void kernel_entry(float* arr, int n, int pivot_index) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float pivot = arr[pivot_index];
    if (arr[idx] < pivot) {
        int j = 0;
        while (j < idx && arr[j] < pivot) j++;
        if (j != idx) {
            float temp = arr[idx];
            arr[idx] = arr[j];
            arr[j] = temp;
        }
    } else if (arr[idx] > pivot) {
        int j = n - 1;
        while (j >= idx && arr[j] > pivot) j--;
        if (j != idx) {
            float temp = arr[idx];
            arr[idx] = arr[j];
            arr[j] = temp;
        }
    }

    __syncthreads();  // Introduce barrier divergence
}

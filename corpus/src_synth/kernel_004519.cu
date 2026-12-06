// task: Bubble sort for very small int arrays (per warp)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - input array, n - number of elements
// bounds: 1 <= n <= warp size
// launch: gridDim.x * blockDim.x >= n

__device__ void bubble_sort(int* a, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n - i - 1; ++j) {
            if (threadIdx.x % 2 == 0 && a[j] > a[j + 1]) {
                int temp = a[j];
                a[j] = a[j + 1];
                a[j + 1] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* a, int n) {
    bubble_sort(a + blockIdx.x * blockDim.x, n);
}

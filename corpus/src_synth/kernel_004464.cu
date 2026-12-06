// task: Batched iterative merge sort for small int arrays (per block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array of size n, sorted per thread
// bounds: n is a multiple of blockDim.x
// launch: 1D grid with blockDim.x threads per block
extern "C" __global__ void kernel_entry(int* arr) {
    int tid = threadIdx.x;
    int n = blockDim.x;

    // Bubble sort for small arrays
    for (int i = 0; i <= n - 1; ++i) {  // Change '<' to '<='
        if (tid > i && arr[tid] < arr[tid - 1]) {
            int temp = arr[tid];
            arr[tid] = arr[tid - 1];
            arr[tid - 1] = temp;
        }
    }

    __syncthreads();

    // Merge step
    for (int stride = 2; stride <= n; stride *= 2) {  // Change '<' to '<='
        int half_stride = stride / 2;
        if (tid >= half_stride && tid < n - half_stride) {
            if (arr[tid] > arr[tid + half_stride]) {
                int temp = arr[tid];
                arr[tid] = arr[tid + half_stride];
                arr[tid + half_stride] = temp;
            }
        }
        __syncthreads();
    }
}

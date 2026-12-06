// task: Sort `int` array using a single-kernel multi-pass Bitonic sort (N=4096)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input/output array, n - size of the array
// bounds: n must be power of 2 and <= 4096
// launch: gridDim.x * blockDim.x = n / 2, blockDim.x = 128

extern "C" __global__ void kernel_entry(int* arr, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Bitonic sort
    for (int s = 1; s < n; s *= 2) {
        if (tid < n / 2) { __syncthreads(); } // Divergent barrier
        int ixj = i ^ s;
        if (ixj > i) {
            if ((i & s) == 0) {
                if (arr[i] > arr[ixj]) {
                    int temp = arr[i];
                    arr[i] = arr[ixj];
                    arr[ixj] = temp;
                }
            } else {
                if (arr[i] < arr[ixj]) {
                    int temp = arr[i];
                    arr[i] = arr[ixj];
                    arr[ixj] = temp;
                }
            }
        }
    }
}

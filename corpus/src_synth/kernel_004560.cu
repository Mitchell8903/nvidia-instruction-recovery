// task: Sort `double` array using odd-even merge sort for N=2048 elements
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array of doubles, N - size of the array
// bounds: N must be a power of 2
// launch: N threads in one block

extern "C" __global__ void kernel_entry(double *arr, int N) {
    const int tid = threadIdx.x;
    double temp;

    // Odd-even merge sort algorithm
    for (int stride = 1; stride < N; stride *= 2) {
        if ((tid % (2 * stride)) == 0) {
            if (tid + stride <= N && arr[tid] > arr[tid + stride]) { // Injected out-of-bounds READ
                temp = arr[tid];
                arr[tid] = arr[tid + stride];
                arr[tid + stride] = temp;
            }
        }
        __syncthreads();
        for (int offset = stride / 2; offset > 0; offset /= 2) {
            if ((tid % (2 * offset)) == 0 && tid + offset < N) {
                if (arr[tid] > arr[tid + offset]) {
                    temp = arr[tid];
                    arr[tid] = arr[tid + offset];
                    arr[tid + offset] = temp;
                }
            }
            __syncthreads();
        }
    }
}

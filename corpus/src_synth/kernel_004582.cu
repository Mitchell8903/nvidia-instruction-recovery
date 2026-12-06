// task: Sort `int` array using a parallel min-max sort for N=32 elements in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array of integers
// bounds: arr is at least 32 elements long
// launch: 1 block, 32 threads
extern "C" __global__ void kernel_entry(int* arr) {
    extern __shared__ int shared_arr[];

    int tid = threadIdx.x;
    shared_arr[tid] = arr[tid];
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        shared_arr[tid] = min(shared_arr[tid], shared_arr[tid + s]); // Removed if condition
        __syncthreads();
    }

    arr[tid] = shared_arr[0];
}

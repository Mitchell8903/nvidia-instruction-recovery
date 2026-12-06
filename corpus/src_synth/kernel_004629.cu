// task: Sort `int` array with custom comparison predicate (e.g., sort by value % 10)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input array to be sorted, n - number of elements in the array, comp - comparison predicate
// bounds: n > 0
// launch: grid-stride loop with dynamic shared memory size

__device__ __forceinline__ int custom_compare(int a, int b) {
    return (a % 10 < b % 10);
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = INT_MAX; // Sentinel value for out-of-bounds access
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && custom_compare(sdata[tid], sdata[tid + s])) {
            int temp = sdata[tid];
            sdata[tid] = sdata[tid + s];
            sdata[tid + s] = temp;
        }
    }

    __syncthreads(); // Removed the synchronization barrier here

    if (i < n) {
        arr[i] = sdata[tid];
    }
}

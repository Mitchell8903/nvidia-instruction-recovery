// task: Selection sort key-value pairs (int key, int value, per block)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys: input keys array; values: input values array; n: number of elements
// bounds: n must be a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be >= n

__device__ __forceinline__ void swap(int& a, int& b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int i = idx; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (keys[i] > keys[j]) {
                keys[i] = keys[j]; // WAW race: multiple threads write to the same memory address
                values[i] = values[j];
            }
        }
    }

    __syncthreads();
}

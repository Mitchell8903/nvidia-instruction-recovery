// task: Search `int` array for first element using a custom `__device__` predicate function
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   array: pointer to the input int array, size: number of elements in the array, pred_func: pointer to the predicate function
// bounds: array must be non-empty (size > 0)
// launch: grid-stride loop with no shared memory

extern "C" __global__ void kernel_entry(int* array, int size, int (*pred_func)(int)) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    if (pred_func(array[index])) {
        // Mark the first element that satisfies the predicate
        __shared__ int result[1];
        result[0] = array[index];

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        // Write the result to global memory
        if (threadIdx.x == 0) {
            array[0] = result[0];
        }
    }
}

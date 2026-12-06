// task: Search `int` array for first element that is a multiple of its index `i`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int *arr - input array to search, int n - size of the array
// bounds: 0 <= i < n, arr[i] is valid for all i
// launch: grid-stride loop, linear memory access

__device__ __forceinline__ bool is_multiple(int val, int idx) {
    return (val % idx == 0) && (idx != 0); // Avoid division by zero
}

extern "C" __global__ void kernel_entry(int *arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return; // Bounds check
    
    while (idx < n) {
        if (is_multiple(arr[idx], idx)) break; // Found a multiple
        __syncthreads(); // Introduce barrier divergence
        idx += gridDim.x * blockDim.x; // Move to the next element in stride
    }
    
    arr[0] = static_cast<int>(idx); // Store the result in arr[0]
}

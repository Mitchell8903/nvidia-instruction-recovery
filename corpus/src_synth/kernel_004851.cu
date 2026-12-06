// task: Binary search `unsigned int` array for exact match
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array, n - size of array, target - value to search for
// bounds: arr is a valid pointer, n >= 0, target is an unsigned int
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(unsigned int* arr, int n, unsigned int target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Modify the bounds check to introduce an out-of-bounds read
        if (arr[idx] == target) {
            __shared__ unsigned int shared_arr[1];
            shared_arr[0] = arr[idx]; // This line can access out of bounds if idx is equal to n
            __syncthreads();
            if (threadIdx.x == 0) {
                arr[0] = 0xFFFFFFFF; // Use a special value to indicate found
            }
        }
    }
}

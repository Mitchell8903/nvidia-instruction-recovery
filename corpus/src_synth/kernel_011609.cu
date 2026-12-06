// task: Reduction to compute the count of prime numbers in an int array (per block, then atomic)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input array of integers, n - number of elements in the array
// bounds: arr is not null, 0 <= n <= MAX_INT
// launch: grid-stride loop with block size equal to array size

__device__ bool is_prime(int num) {
    if (num <= 1) return false;
    for (int i = 2; i * i <= num; ++i) {
        if (num % i == 0) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(const int* arr, int n, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // bounds check
    if (idx >= n) return;

    bool prime = is_prime(arr[idx]);
    if (threadIdx.x % 2 == 0) __syncthreads();  // Divergent barrier
    atomicAdd(result, prime);
}

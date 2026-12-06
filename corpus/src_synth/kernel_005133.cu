// task: Search `float` array for values that are prime factors of a given number `N`
// injection_type: oob_read

// args:   N - the number to find prime factors of, arr - array of floats to search, size - size of the array
// bounds: N is a positive integer, arr contains only non-negative float values, size is a positive integer
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ int is_prime(int n) {
    if (n <= 1) return 0;
    for (int i = 2; i * i <= n; ++i) {
        if (n % i == 0) return 0;
    }
    return 1;
}

extern "C" __global__ void kernel_entry(float N, float* arr, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Injection: Remove bounds check
        int value = static_cast<int>(arr[idx]);  // Injection: Shift read index by +1
        if (is_prime(value)) {
            arr[idx] = N;  // Assuming some way to mark or use the prime factors found
            // For this example, we just write back the number to indicate it's a prime factor
        }
    }
}

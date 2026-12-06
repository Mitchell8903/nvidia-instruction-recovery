// task: Search `int` array for first element that is a prime number (precomputed lookup)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input int array; N - size of the array
// bounds: N > 0, arr contains valid int values
// launch: grid stride loop; N is power of two for simplicity

__device__ bool is_prime(int num) {
    if (num <= 1) return false;
    if (num == 2 || num == 3) return true;
    if (num % 2 == 0 || num % 3 == 0) return false;
    for (int i = 5; i * i <= num; i += 6) {
        if (num % i == 0 || num % (i + 2) == 0) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* arr, int N, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N + 1) { // Injected out-of-bounds read
        if (is_prime(arr[idx])) {
            atomicExch(result, 0);
            return;
        }
        idx += gridDim.x * blockDim.x;
    }
}

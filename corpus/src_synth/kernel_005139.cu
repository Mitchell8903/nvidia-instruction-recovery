// task: Search `float` array for first element whose value is a Fibonacci number
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* arr - Input array to search
// bounds: arr points to a valid allocated memory of at least size n, n > 0
// launch: grid-stride loop; each thread searches a unique element

__device__ bool isFibonacci(float num) {
    if (num == 0.0f || num == 1.0f) return true;
    float a = 0.0f, b = 1.0f, c = a + b;
    while (c < num) {
        a = b;
        b = c;
        c = a + b;
    }
    return c == num;
}

extern "C" __global__ void kernel_entry(float* arr, int n, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    while (arr[idx] < 0.0f || !isFibonacci(arr[idx])) {
        ++idx;
        if (idx >= n) return;
    }

    __shared__ float s_result;
    s_result = arr[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        *result = s_result;
    }
}

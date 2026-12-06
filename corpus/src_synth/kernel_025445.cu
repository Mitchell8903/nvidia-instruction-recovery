// task: Perform vector-matrix product for single inference (int8 quantized)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v - input vector of size n, m - matrix of size n x k, out - output vector of size k, n - number of elements in vector, k - number of elements in each row of the matrix
// bounds: n > 0, k > 0
// launch: gridDim.x * blockDim.x >= k
extern "C" __global__ void kernel_entry(int8_t* v, int8_t* m, int32_t* out, int n, int k) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < k) {
        int32_t sum = 0;
        for (long long i = 0; i <= n; ++i) { // Remove the bounds guard on the write index
            sum += v[i] * m[i * k + tid]; // Shift the write index by +1
        }
        out[tid] = sum;
    }
}

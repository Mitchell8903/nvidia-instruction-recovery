// task: Sparse matrix outer product for COO format (A = u*v.T) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u - float* (input vector), v - float* (input vector), A - float* (output sparse matrix)
// bounds: u and v must be of length N, A is of size M*N where M is the number of non-zero elements in the output matrix
// launch: gridDim.x * blockDim.x should be at least the number of non-zero elements in the output matrix

__device__ float dot_product(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    A[idx] = dot_product(u, &v[N - idx], N);
}

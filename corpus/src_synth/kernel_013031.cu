// task: Batched matrix element-wise reciprocal (C_b[m,n]=1/A_b[m,n]) for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_b: input matrix, C_b: output matrix, m: number of rows, n: number of columns
// bounds: 0 <= i < m, 0 <= j < n
// launch: (m/n, n)
extern "C" __global__ void kernel_entry(float* A_b, float* C_b, int m, int n) {
    const long long idx = blockIdx.x * blockDim.y + threadIdx.y;
    const long long idy = blockIdx.y * blockDim.x + threadIdx.x;

    if (idx < m && idy < n) {
        C_b[idy] = 1.0f / A_b[idx * n + idy]; // WAW race: multiple threads write to C_b[idy]
    }
}

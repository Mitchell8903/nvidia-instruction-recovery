// task: ELL SpMV for float, output vector y pre-filled
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - ell matrix data, ia - row pointers, ja - column indices, x - input vector, y - output vector (pre-filled)
// bounds: A has N non-zero elements, 0 <= i < N, 0 <= j < C for each element
// launch: grid stride loop with dynamic shared memory

__device__ float ell_row_dot(int row, const float* __restrict__ A, const int* __restrict__ ia, const int* __restrict__ ja, const float* __restrict__ x) {
    float dot = 0.0f;
    for (int k = ia[row]; k < ia[row + 1]; ++k) {
        dot += A[k] * x[ja[k]];
    }
    return dot;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ A, const int* __restrict__ ia, const int* __restrict__ ja, const float* __restrict__ x, float* __restrict__ y) {
    extern __shared__ float s_dot[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        s_dot[threadIdx.x] = ell_row_dot(row, A, ia, ja, x);
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                s_dot[threadIdx.x] += s_dot[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            atomicAdd(&y[row], s_dot[0]);
        }
    }
}

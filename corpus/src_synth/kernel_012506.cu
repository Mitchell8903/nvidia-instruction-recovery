// task: Sparse matrix-vector multiply (DIA, float, y=A*x, cooperative groups for diagonal distribution)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_data: pointer to DIA format data array, A_offsets: pointer to offsets array, A_num_diagonals: number of diagonals, x: input vector, y: output vector
// bounds: A_data and A_offsets are valid for 0 <= i < A_size * A_num_diagonals; x and y are valid for 0 <= i < A_size
// launch: grid size: (1, 1, 1), block size: (A_block_size, 1, 1); cooperative groups required

extern "C" __global__ void kernel_entry(float* A_data, int* A_offsets, int A_num_diagonals, float* x, float* y) {
    extern __shared__ float s_A[];

    const int A_size = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= A_size) return;

    float result = 0.0f;

    for (int d = 0; d < A_num_diagonals; ++d) {
        long long offset = static_cast<long long>(A_offsets[d]) * A_size + idx;
        if (offset >= 0 && offset < A_size * A_num_diagonals) {
            result += A_data[offset] * x[idx];
        }
    }

    s_A[threadIdx.x] = result; // Remove bounds check

    __syncthreads();

    int tid = threadIdx.x % blockDim.x;
    int stride = blockDim.x / warpSize;

    while (stride > 0) {
        if (tid < stride) {
            s_A[tid] += s_A[tid + stride];
        }
        __syncthreads();
        stride /= 2;
    }

    if (tid == 0) {
        y[blockIdx.x] = s_A[0];
    }
}

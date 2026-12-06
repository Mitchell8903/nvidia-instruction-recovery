// task: HYB SpMV for float with shared memory for x block
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (float*): input vector, y (float*): output vector, AcolIdx (int*): column indices, ArowPtr (int*): row pointers, Aval (float*): non-zero values, nnz (int): number of non-zero elements
// bounds: x and y must be large enough to hold the output; AcolIdx, ArowPtr, and Aval must be valid for the given nnz
// launch: block size must be a multiple of 32

__device__ float dot_product(const float* x, const int* colIdx, const float* Aval, int start, int end) {
    float sum = 0.0f;
    for (int i = start; i < end; ++i) {
        sum += x[colIdx[i]] * Aval[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* y, const int* AcolIdx, const float* Aval, const int* ArowPtr, int nnz) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nnz) {
        return;
    }

    extern __shared__ float shared[];
    int localRow = threadIdx.x / 32;
    int lane = threadIdx.x % 32;

    int start = ArowPtr[row];
    int end = ArowPtr[row + 1];

    if (localRow < (end - start) / 32 + 1) {
        shared[lane] = dot_product(&y[AcolIdx[start + localRow * 32]], AcolIdx, Aval, start + localRow * 32, min(end, start + (localRow + 1) * 32));
    } else {
        shared[lane] = 0.0f;
    }

    __syncthreads();

    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            sum += shared[i];
        }
        y[row] = sum;
    }
}

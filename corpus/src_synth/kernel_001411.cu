// task: Matrix-Vector multiplication with sparse weight matrix (CSC format) for half.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   wVal: values of non-zero elements in the sparse CSC matrix, wRowIdx: row indices of non-zero elements, wColPtr: column pointers, vIn: input vector, vOut: output vector
// bounds: n > 0, nnz > 0, wVal and wRowIdx sizes match nnz, wColPtr size is n+1, vIn and vOut sizes are n
// launch: gridDim.x * blockDim.x = n, gridDim.y * blockDim.y = 1

extern "C" __global__ void kernel_entry(float* wVal, int* wRowIdx, int* wColPtr, float* vIn, float* vOut) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int i = wColPtr[tid]; i < wColPtr[tid + 1]; ++i) {
        sum += wVal[i] * vIn[wRowIdx[i]];
    }
    __syncthreads(); // Remove this line to introduce a WAR data race
    vOut[tid] = sum;
}

// task: Transpose sparse matrix (COO, float, A^T, in-place sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__
void swap(float& a, float& b) {
    float t = a;
    a = b;
    b = t;
}

extern "C" __global__
void kernel_entry(int* rowPtr, int* colIdx, float* values, int rows, int cols, int nnz) {
    extern __shared__ int s_rowIdx[];
    extern __shared__ float s_values[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < nnz) {
        s_rowIdx[tid] = rowPtr[colIdx[gid]];
        s_values[tid] = values[gid];
        colIdx[gid] = s_rowIdx[tid];
        rowPtr[s_rowIdx[tid]] = gid;
    }

    // Removed the sync here to introduce WAR
    __syncthreads();

    int start = (gid / rows) * rows;
    for (int i = 0; i < cols; ++i) {
        if (colIdx[start + i] == tid) {
            swap(values[start + i], s_values[gid - start]);
        }
    }

    __syncthreads();

    if (gid < nnz) {
        colIdx[gid] = tid;
        rowPtr[tid] = s_rowIdx[gid];
        values[gid] = s_values[gid];
    }
}

// task: Vector dot product using shared memory for reduction tree (sum(A[i]*B[i])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, N - number of elements in vectors
// bounds: A and B must be at least N elements long
// launch: grid stride loop with variable block size

__device__ float dotProduct(float *A, float *B, int i) {
    return A[i] * B[i];
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *result, int N) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = bid * blockDim.x + tid;

    if (i < N) {
        sdata[tid] = dotProduct(A, B, i);
    } else {
        sdata[tid] = 0.0f;
    }

    // Removed __syncthreads() here to introduce a RAW race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}

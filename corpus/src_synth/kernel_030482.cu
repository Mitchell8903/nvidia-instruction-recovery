// task: CEM reduction sum over grid (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of floats, N - number of elements in A
// bounds: N >= 1
// launch: <<<gridSize, blockSize>>> where gridSize * blockSize * sizeof(float) <= GPU memory

__device__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* A, float* result, int N) {
    __shared__ float sdata[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    if (i < N) {
        sum = A[i];
    }

    sum = warpReduceSum(sum);

    if (tid == 0) {
        sdata[threadIdx.x] = sum;
        __syncthreads();

        int size = blockDim.x;
        while (size > 32) {
            if (threadIdx.x < size / 2) {
                sdata[threadIdx.x] += sdata[threadIdx.x + size / 2];
            }
            __syncthreads();
            size /= 2;
        }

        if (threadIdx.x == 0) {
            result[blockIdx.x] = sdata[0];
        }
    } else {
        __syncthreads(); // Divergent barrier
    }
}

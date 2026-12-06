// task: Warp-level reduction for finding minimum IK error across trials (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* ikErrors - Pointer to array of IK errors per trial.
// bounds: 0 <= i < gridDim.x * blockDim.x, 0 <= ikErrors[i] < max_error_value
// launch: Multiple threads per block with gridDim.x * blockDim.x >= numTrials

__device__ float warpReduceMin(float val) {
    for (int offset = warpSize / 2; offset > 32; offset >>= 1) {
        val = fminf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    for (int offset = 32; offset > 1; offset >>= 1) {
        val = fminf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__device__ float blockReduceMin(float val) {
    const int warpSize = 32;
    __shared__ float shared[warpSize];
    int tid = threadIdx.x % warpSize;
    if (tid < blockDim.x / warpSize) {
        shared[tid] = warpReduceMin(val);
        __syncthreads();
    }
    if (tid == 0) {
        val = shared[0];
        for (int i = 1; i < blockDim.x / warpSize; ++i) {
            val = fminf(val, shared[i]);
        }
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* ikErrors, float* minError, int numTrials) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < numTrials) {
        __shared__ float blockMin[32];
        int lane = threadIdx.x % warpSize;
        int i = tid - 1; // Shift read index by +1
        while (i < numTrials) {
            blockMin[lane] = ikErrors[i];
            i += blockDim.x * gridDim.x;
        }
        __syncthreads();
        blockMin[lane] = blockReduceMin(blockMin[lane]);
        if (lane == 0) {
            minError[blockIdx.x] = blockMin[lane];
        }
    }
}

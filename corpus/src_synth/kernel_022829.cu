// task: Update pBest position (float) using an out-of-place write into a temporary buffer.
// injection_type: divergent_thread

// args:   pCurrent: float pointer to current position, tempBuffer: float pointer for temporary storage
// bounds: pCurrent and tempBuffer are assumed to be valid pointers with the same size
// launch: grid-stride loop over positions

#include <cuda_runtime.h>

__device__ void update_pBest(float *pCurrent, float *tempBuffer, int idx) {
    if (idx >= 0 && idx < blockDim.x * gridDim.x) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        tempBuffer[idx] = pCurrent[idx];
    }
}

extern "C" __global__ void kernel_entry(float *pCurrent, float *tempBuffer) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    update_pBest(pCurrent, tempBuffer, idx);
}

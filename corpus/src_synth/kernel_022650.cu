// task: Update pBest position (half) and pBest fitness with a conditional write.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - current position
// bounds: pos is a pointer to float, n is the number of elements in pos
// launch: grid-stride loop over all positions

__device__ void update_pBest(float* pBestPos, float* pBestFit, const float* pos, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Update pBest position and fitness
        if (pos[idx] > pBestFit[idx]) {
            pBestFit[idx] = pos[idx];
        }
        pBestPos[idx] = pos[idx];  // Removed __syncthreads() here
    }
}

extern "C" __global__ void kernel_entry(float* pBestPos, float* pBestFit, const float* pos, int n) {
    update_pBest(pBestPos, pBestFit, pos, n);
}

// task: Update pBest position (float) and fitness in a memory-optimized way (struct of arrays).
// injection_type: divergent_thread

// args:   pBestPos: float pointer to particle best positions, pBestFit: float pointer to particle best fitnesses, pos: float pointer to current positions, fit: float pointer to current fitnesses, size: int number of particles
// bounds: 0 <= i < size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* pBestPos, float* pBestFit, const float* pos, const float* fit, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        if (fit[i] > pBestFit[i]) {
            if (threadIdx.x % 2 == 0) {
                __syncthreads();
            }
            pBestPos[3 * i] = pos[3 * i];
            pBestPos[3 * i + 1] = pos[3 * i + 1];
            pBestPos[3 * i + 2] = pos[3 * i + 2];
            pBestFit[i] = fit[i];
        }
    }
}

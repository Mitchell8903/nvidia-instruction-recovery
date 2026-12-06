// task: Update pBest position (double) with a decaying memory of past bests.
// injection_type: oob_read

extern "C" __global__ void kernel_entry(double* pBest, double newBest, double decayFactor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 1) return; // Only thread 0 updates the best position
    
    __shared__ double shared_pBest[1];
    shared_pBest[0] = pBest[0]; // OOB read: using an out-of-bounds index
    __syncthreads();
    
    double currentBest = shared_pBest[0];
    double newPBest = (currentBest * decayFactor) + (newBest * (1.0 - decayFactor));
    
    if (newPBest > currentBest) {
        pBest[0] = newPBest;
    }
}

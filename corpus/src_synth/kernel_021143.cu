// task: Apply a gain factor to reward signals (float, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rewardSignals: input/output array of floats, gainFactor: float value to multiply with each element
// bounds: rewardSignals is at least length N where N is a positive integer
// launch: grid-stride loop over elements of rewardSignals

extern "C" __global__ void kernel_entry(float* rewardSignals, float gainFactor, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed __syncthreads() here
        rewardSignals[idx] *= gainFactor;
    }
}

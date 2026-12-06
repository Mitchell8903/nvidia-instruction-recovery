// task: Calculate Expected Positive Exposure (EPE) per counterparty (float, Monte Carlo average)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   exposure: float array of exposures for each counterparty
//         weights: float array of weights for each counterparty
//         numCounterparties: int number of counterparties
// bounds: exposure and weights are aligned, both arrays have at least numCounterparties elements
// launch: 1 block with exactly one thread

extern "C" __global__ void kernel_entry(float* exposure, float* weights, int numCounterparties) {
    const int idx = threadIdx.x;
    if (idx >= numCounterparties) return;

    float epe = 0.0f;
    for (long long i = idx; i < numCounterparties; i += blockDim.x) {
        if (exposure[i] > 0) {
            epe += exposure[i] * weights[i];
        }
    }

    __shared__ float shared_epe[1];
    shared_epe[threadIdx.x] = epe;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_epe[threadIdx.x] += shared_epe[threadIdx.x + s];
        }
        // Removed __syncthreads() here to introduce WAR data race
    }

    if (threadIdx.x == 0) {
        exposure[0] = shared_epe[0];
    }
}

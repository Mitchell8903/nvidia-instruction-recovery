// task: Perform roulette wheel selection with multiple concurrent "spinners" per block.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* probabilities, float* spins, int* results, int numSpinners) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSpinners) return;

    __shared__ float sharedProb[256];
    int tid = threadIdx.x;
    if (tid < 256) {
        sharedProb[tid] = probabilities[idx];
    }
    __syncthreads();

    float cumulative = 0.0f;
    for (int i = tid; i <= 256; ++i) { // Change to 'i <= 256'
        cumulative += sharedProb[i]; // Change 'sharedProb[i]' to 'sharedProb[i + 1]'
        if (cumulative > spins[idx]) {
            results[idx] = i;
            break;
        }
    }
}

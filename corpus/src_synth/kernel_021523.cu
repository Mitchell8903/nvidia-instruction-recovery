// task: Find float global best fitness and corresponding leader salp atomically
// injection_type: safe

#include <cuda_runtime.h>

// args:   fitnesses - array of global fitness values
// bounds: fitnesses is at least 1 element long
// launch: grid-stride loop, block size multiple of warp size, threads per block = blockDim.x
extern "C" __global__ void kernel_entry(float* fitnesses, int numSalps, float* bestFitness, int* bestIndex) {
    extern __shared__ float s_bestFitness[];
    extern __shared__ int s_bestIndex[];

    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numSalps) return;

    float localBestFitness = fitnesses[idx];
    int localBestIndex = idx;

    // Reduce within block
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        __syncthreads();
        if (threadIdx.x < offset && idx + offset < numSalps) {
            if (fitnesses[idx + offset] > localBestFitness || 
                (fitnesses[idx + offset] == localBestFitness && idx + offset < localBestIndex)) {
                localBestFitness = fitnesses[idx + offset];
                localBestIndex = idx + offset;
            }
        }
    }

    s_bestFitness[threadIdx.x] = localBestFitness;
    s_bestIndex[threadIdx.x] = localBestIndex;
    __syncthreads();

    // Reduce across blocks
    if (threadIdx.x == 0) {
        float globalBestFitness = s_bestFitness[0];
        int globalBestIndex = s_bestIndex[0];

        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            __syncthreads();
            if (i > threadIdx.x && s_bestFitness[i] > globalBestFitness || 
                (s_bestFitness[i] == globalBestFitness && s_bestIndex[i] < globalBestIndex)) {
                globalBestFitness = s_bestFitness[i];
                globalBestIndex = s_bestIndex[i];
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            *bestFitness = globalBestFitness;
            *bestIndex = globalBestIndex;
        }
    }
}

// task: Abandon a fraction of worst float host nests and generate new ones randomly
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputHostNestData (float*): Input data representing nests.
//         numNests (int): Number of nests.
//         fractionToAbandon (float): Fraction of worst nests to abandon.
//         randomSeed (unsigned int): Seed for random number generation.
// bounds: numNests > 0, 0 <= fractionToAbandon <= 1
// launch: block size: 256, grid size: (numNests + 255) / 256

__device__ float randomFloat(unsigned int seed) {
    return ((seed >> 8u) * 3478901u + 13579u) / 1000000.0f;
}

extern "C" __global__ void kernel_entry(float* inputHostNestData, int numNests, float fractionToAbandon, unsigned int randomSeed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numNests) {
        return;
    }

    // Calculate the threshold for abandoning nests
    float threshold = -float(numNests) * fractionToAbandon;

    // Abandon worst nests randomly
    if (inputHostNestData[idx] < threshold) {
        unsigned int randIdx = randomSeed + idx;
        randIdx ^= randIdx << 13u;
        randIdx ^= randIdx >> 7u;
        randIdx ^= randIdx << 17u;

        float newNestValue = randomFloat(randIdx);
        inputHostNestData[idx] = newNestValue; // Race condition here
    }
}

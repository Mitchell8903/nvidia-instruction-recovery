// task: Evaluate fitness of int chromosomes with a target sum constraint.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   chromosomes: input array of int chromosomes, targetSum: target sum constraint
// bounds: chromosomes is a 2D array with dimensions (blockDim.x * gridDim.x) x (blockDim.y * gridDim.y)
// launch: grid size should match the number of unique chromosomes, block size can be adjusted

extern "C" __global__ void kernel_entry(int* chromosomes, int targetSum, int* fitnessScores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x * blockDim.y * gridDim.y) {
        int row = idx / (blockDim.x * blockDim.y);
        int col = idx % (blockDim.x * blockDim.y);

        // Calculate the sum of the chromosome
        int sum = 0;
        for (int i = 0; i < blockDim.x * blockDim.y; ++i) {
            sum += chromosomes[row * blockDim.x * blockDim.y + i];
        }

        // Check if the sum matches the target sum
        if (sum == targetSum) {
            fitnessScores[idx] = 1;
        } else {
            fitnessScores[idx] = 0;
        }
    }
}

// task: Filter out peptides with common contaminants (char, string matching)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_CONTAMINANTS 100

extern "C" __global__ void kernel_entry(const char* inputPeptides, int numPeptides, const char** contaminants, int numContaminants, bool* result) {
    int peptideIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (peptideIndex >= numPeptides) return;

    for (int contaminantIndex = 0; contaminantIndex < numContaminants; ++contaminantIndex) {
        const char* currentContaminant = contaminants[contaminantIndex];
        int contaminantLength = 0;
        while (currentContaminant[contaminantLength] != '\0') ++contaminantLength;

        bool isMatch = false;
        for (int i = 0; inputPeptides[peptideIndex + i] != '\0'; ++i) {
            if (inputPeptides[peptideIndex + i] == currentContaminant[i]) {
                if (i == contaminantLength - 1) {
                    isMatch = true;
                    break;
                }
            } else {
                break;
            }
        }

        if (isMatch) {
            result[peptideIndex] = false;
            // Removed __syncthreads()
            return;
        }
    }

    result[peptideIndex] = true;
}

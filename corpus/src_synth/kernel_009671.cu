// task: Perform protein inference using a parsimony approach (int, graph, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   proteins: [in] int* - Array of protein sequences.
// bounds: proteins[i][j] is in the range [0, 255].
// launch: Each thread processes a single position across all proteins.

extern "C" __global__ void kernel_entry(int* proteins, int numProteins, int seqLength) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;

    if (pos >= seqLength) return;

    __shared__ int sharedProtein[256];
    sharedProtein[threadIdx.x] = 0;
    // Removed the first syncthreads()
    for (int i = 0; i < numProteins; ++i) {
        int proteinValue = proteins[i * seqLength + pos];
        if (proteinValue >= 0 && proteinValue < 256) {
            atomicAdd(&sharedProtein[proteinValue], 1);
        }
    }

    __syncthreads();

    int minCount = 256;
    for (int i = 0; i < 256; ++i) {
        if (sharedProtein[i] < minCount) {
            minCount = sharedProtein[i];
        }
    }

    __syncthreads();

    for (int i = 0; i < numProteins; ++i) {
        int proteinValue = proteins[i * seqLength + pos];
        if (proteinValue >= 0 && proteinValue < 256) {
            if (sharedProtein[proteinValue] == minCount) {
                atomicAdd(&proteins[i * seqLength + pos], 100);
            }
        }
    }

    __syncthreads();
}

// task: Search a PTM database for specific mass shifts (float, hash lookup)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   searchMasses - array of masses to search for
// bounds: searchMasses is at least 1 element long
// launch: grid-stride loop, variable block size

extern "C" __global__ void kernel_entry(float* database, float* searchMasses, int* results, int dbSize, int numSearches) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numSearches) {
        float targetMass = searchMasses[idx];
        for (long long i = 0; i < dbSize; ++i) {
            if (database[i] == targetMass) {
                results[idx] = static_cast<int>(i);
                break;
            }
        }
    }
}

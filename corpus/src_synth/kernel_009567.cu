// task: Perform parallel hash lookup for peptide sequences in a dictionary (long long, int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dict: pointer to the dictionary of peptide sequences, type long long
//         dictSize: number of entries in the dictionary, type int
//         query: pointer to the peptide sequence being queried, type long long
//         result: pointer to store the result index if found, type int*
// bounds: 0 <= dictSize < INT_MAX, 0 <= *result < INT_MAX
// launch: grid-stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(long long* dict, int dictSize, long long query, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dictSize) return;

    if (dict[idx] == query) {
        *result = idx;  // Removed atomic and sync for race
        for (int i = 1; i < gridDim.x * blockDim.x; ++i) {
            if ((blockIdx.x * blockDim.x + threadIdx.x - i) >= 0 && dict[blockIdx.x * blockDim.x + threadIdx.x - i] == query) {
                *result = blockIdx.x * blockDim.x + threadIdx.x - i;
                break;
            }
        }
    }

    __syncthreads();
}

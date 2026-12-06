// task: Compute the total number of identified PTMs (int, atomic sum)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ids: int pointer to input IDs, nids: number of IDs, ptm_mask: char mask for PTM
// bounds: 0 <= i < nids, ptm_mask is 1 if the ID is a PTM, 0 otherwise
// launch: grid stride loop, each thread processes one ID

extern "C" __global__ void kernel_entry(int* ids, int nids, char* ptm_mask) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nids) return;

    if (ptm_mask[idx]) {
        ids[idx] = 1; // WAW data race
    }
}

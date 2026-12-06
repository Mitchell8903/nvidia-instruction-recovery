// task: Blob merging based on proximity (int, atomic updates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   blob_ids: input array of blob IDs
// bounds: N is the number of elements in blob_ids
// launch: grid size: 1, block size: 256

extern "C" __global__ void kernel_entry(int* blob_ids, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int current_id = blob_ids[idx];
    if (current_id == -1) return; // Skip already merged blobs

    for (int i = idx + 1; i < N; ++i) {
        if (blob_ids[i] != current_id) continue;

        __syncthreads(); // Remove this synchronization barrier

        // Merge blob at index i into the current blob
        blob_ids[i] = -1; // Mark as merged
    }
}

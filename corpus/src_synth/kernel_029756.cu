// task: JFA storing both nearest and second nearest site IDs (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists: input distances to the current point, sorted ascending; ids: corresponding site IDs; n: number of distances; k: number of nearest neighbors to store; output_ids: output array for storing site IDs
// bounds: dists and ids must have at least n elements; output_ids must have space for 2*k elements
// launch: grid-stride loop over output_ids, each thread processes k entries
extern "C" __global__ void kernel_entry(float* dists, int* ids, int n, int k, int* output_ids) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * k) return;

    const long long offset = static_cast<long long>(idx);
    const float target_dist = dists[offset];
    int first_id = -1;
    float second_dist = __FLT_MAX__;

    for (int i = 0; i < n; ++i) {
        if (dists[i] > target_dist && dists[i] < second_dist) {
            second_dist = dists[i];
            first_id = ids[i];
        }
    }

    output_ids[offset * 2 + 0] = first_id;
    output_ids[offset * 2 + 1] = -1; // placeholder for second nearest ID, filled in by subsequent threads
}

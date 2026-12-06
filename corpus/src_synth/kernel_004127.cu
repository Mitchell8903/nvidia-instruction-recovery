// task: SCC component assignment using atomicMin (int component_id)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float* array of vertex positions, nverts: int number of vertices, component_ids: int* output array of component IDs
// bounds: input and component_ids are valid for [0, nverts-1]
// launch: threads per block <= nverts
extern "C" __global__ void kernel_entry(float* input, int nverts, int* component_ids) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= nverts) return;

    float min_dist = __FLT_MAX__;
    int min_id = -1;

    for (int j = 0; j < nverts; ++j) {
        if (j == idx) continue;

        float dist = input[idx] - input[j];
        if (dist < min_dist) {
            min_dist = dist;
            min_id = component_ids[j];
        }
    }

    __syncthreads(); // Barrier divergence: only some threads reach this point

    atomicMin(&component_ids[idx], min_id);
}

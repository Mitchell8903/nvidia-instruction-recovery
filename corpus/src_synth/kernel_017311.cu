// task: Generate a list of "active" fracture edges for remeshing (int edge_id, float stress_level, atomic write to list)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   edge_id: int - unique identifier for each edge
//         stress_level: float - current stress level at the edge
//         fracture_list: int* - pointer to output list of active edges
// bounds: grid and block sizes are positive, stress_level is within [0, 1]
// launch: dynamic parallelism or single kernel with shared memory

__device__ void atomic_write(int* list, int idx, int value) {
    if (idx >= 0 && idx < blockDim.x * gridDim.x) {
        atomicAdd(list + idx, value);
    }
}

extern "C" __global__ void kernel_entry(const int* edge_id, const float* stress_level, int* fracture_list, int list_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x && idx < list_size) {
        if (stress_level[idx] > 0.5f) { // threshold for activation
            atomic_write(fracture_list, idx + 1, edge_id[idx]); // oob read introduced here
        }
    }
}

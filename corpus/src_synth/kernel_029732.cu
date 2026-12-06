// task: JFA propagation step (half, variable jump distance, update ID and coords).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ids: input IDs, coords: input coordinates, jumps: jump distances, new_ids: output IDs, new_coords: output coordinates
// bounds: ids and coords are of size N; jumps is of size M; N >= M
// launch: grid-stride loop, full blocks

__device__ float calculate_new_coord(float coord, int jump) {
    return coord + static_cast<float>(jump);
}

extern "C" __global__ void kernel_entry(int* ids, float* coords, const int* jumps, int* new_ids, float* new_coords, int N, int M) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        new_ids[tid] = 0;
        new_coords[tid] = 0.0f;
        for (int j = 0; j < M; ++j) {
            if (ids[tid] == jumps[j]) {
                new_ids[tid] = ids[tid + 1];
                new_coords[tid] = calculate_new_coord(coords[tid], jumps[j]);
                break;
            }
        }
    }
}

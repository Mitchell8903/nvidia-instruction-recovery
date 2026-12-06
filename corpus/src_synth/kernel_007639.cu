// task: Compute a combined hash and sort key for particle ID and grid ID (ulong)
// injection_type: safe

#include <cuda_runtime.h>

// args:   part_id: particle ID (ulong), grid_id: grid ID (ulong)
// bounds: part_id >= 0, grid_id >= 0
// launch: gridDim.x * blockDim.x * sizeof(ulong) <= max_shared_memory

extern "C" __global__ void kernel_entry(ulong* out, ulong* part_ids, ulong* grid_ids, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    ulong part_id = part_ids[idx];
    ulong grid_id = grid_ids[idx];

    // Combine hash and sort key
    out[idx] = (part_id << 32) | grid_id;
}

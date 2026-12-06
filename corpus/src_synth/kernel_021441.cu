// task: Batched update of float grey wolf positions for independent packs
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (float*, input/output): array of wolf positions, packed by pack_id, then dim
// bounds: pos is at least pack_count * dim elements long
// launch: grid = (pack_count, 1), block = (dim, 1)

extern "C" __global__ void kernel_entry(float* pos, int pack_id, int dim) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= dim) { // <<-- Change from < to <=
        long long global_idx = static_cast<long long>(blockIdx.y) * dim + idx;
        pos[global_idx] += pos[global_idx];
    }
}

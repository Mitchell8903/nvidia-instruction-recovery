// task: Fetch material index from hit primitive (int).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* hit_primitives, int* material_indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int hit_primitive = hit_primitives[idx];
    if (hit_primitive < 0 || hit_primitive >= gridDim.x * blockDim.x) return;

    // Out-of-bounds read vulnerability
    material_indices[idx] = __ldg(&material_indices[hit_primitive + 1]);
}

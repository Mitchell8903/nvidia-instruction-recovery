// task: Sort rays by material ID for shading coherence (int ray_indices, int material_ids, cooperative groups sort).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ray_indices (input): indices of rays to sort, int* array
//         material_ids (input): material IDs for each ray, int* array
//         output (output): sorted indices, int* array
// bounds: len(ray_indices) == len(material_ids)
// launch: 1 block per warp, cooperative groups sort
extern "C" __global__ void kernel_entry(int* ray_indices, int* material_ids, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    int id = -1;
    int min_mat_id = 2147483647; // INT_MAX
    for (int i = idx; i < gridDim.x * blockDim.x; i += blockDim.x) {
        if (material_ids[i] < min_mat_id) {
            min_mat_id = material_ids[i];
            id = ray_indices[i];
        }
    }

    atomicMin(&output[id + 1], min_mat_id); // OOB WRITE
}

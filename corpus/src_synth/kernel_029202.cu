// task: Extract point cloud segments belonging to specific objects (float3, input object IDs, output separate clouds)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: float3, object_ids: char, output_clouds: float3*, num_objects: int
// bounds: points and object_ids have the same size
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(float3* points, char* object_ids, float3** output_clouds, int num_objects) {
    long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx < 0 || point_idx >= gridDim.x * blockDim.x) return;

    char object_id = object_ids[point_idx];
    if (object_id < 0 || object_id >= num_objects) return;

    output_clouds[object_id][point_idx] = points[point_idx + 1]; // Out-of-bounds read
}

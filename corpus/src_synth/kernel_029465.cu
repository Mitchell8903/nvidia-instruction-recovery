// task: Generate level-of-detail (LOD) based on hierarchical simplification (vertex IDs, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos[3]: vertex positions, ids[2]: original and LOD vertex IDs, dists[1]: distance to viewer
// bounds: 0 <= ids[i] < max_vertices, dists[i] >= 0.0
// launch: grid-stride loop with max_vertices vertices

__device__ float calc_distance(float3 p1, float3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y) + (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(float3* pos, int2* ids, float* dists, float threshold) {
    const long long vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= ids[0].y) return; // max_vertices

    const int original_id = ids[vid].x;
    const int lod_id = ids[vid].y;

    float3 pos1 = pos[original_id];
    float3 pos2 = pos[lod_id];

    const float dist = calc_distance(pos1, pos2);
    dists[vid] = dist; // WAW race here: multiple threads can write to the same address

    if (dist < threshold) {
        ids[vid].x = lod_id;
    }
}

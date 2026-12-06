// task: Compute per-vertex bitangents from normals and tangents (fused, float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nverts - number of vertices, floats[9*nverts] - tangents and normals, floats[3*nverts] - output bitangents
// bounds: nverts > 0, data arrays are properly aligned and large enough to hold all elements
// launch: gridDim.x * blockDim.x >= nverts

extern "C" __global__ void kernel_entry(int nverts, float* tangents_normals, float* bitangents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nverts) {
        float3 tangent = make_float3(tangents_normals[idx * 9], tangents_normals[idx * 9 + 1], tangents_normals[idx * 9 + 2]);
        float3 normal = make_float3(tangents_normals[idx * 9 + 3], tangents_normals[idx * 9 + 4], tangents_normals[idx * 9 + 5]);

        // Compute bitangent as the cross product of tangent and normal
        float3 bitangent = make_float3(
            tangent.y * normal.z - tangent.z * normal.y,
            tangent.z * normal.x - tangent.x * normal.z,
            tangent.x * normal.y - tangent.y * normal.x
        );

        // Store the computed bitangent without synchronization
        bitangents[idx * 3] = bitangent.x;
        bitangents[idx * 3 + 1] = bitangent.y;
        bitangents[idx * 3 + 2] = bitangent.z;
    }
}

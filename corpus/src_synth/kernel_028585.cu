// task: Lookup float embedding from a table with out-of-bounds index handling (return zero vector)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   embeddings [float*], size [int], idxs [int*], out [float*]
// bounds: 0 <= idxs[i] < size for all i
// launch: N threads, where N is the number of elements in idxs

__device__ float3 lookup_embedding(float4* embeddings, int id) {
    if (id >= 0 && id < embeddings->x) {
        return make_float3(embeddings[id].y, embeddings[id].z, embeddings[id].w);
    } else {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
}

extern "C" __global__ void kernel_entry(float4* embeddings, int size, int* idxs, float3* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < gridDim.x * blockDim.x) {
        float3 result = lookup_embedding(embeddings, idxs[tid]);
        // Remove the conditional check to allow multiple threads to write
        out[tid] = result;  // WAW data race: multiple threads may write to the same address in `out`
    }
}

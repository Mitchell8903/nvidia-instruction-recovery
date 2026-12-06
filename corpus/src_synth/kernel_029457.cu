// task: Compute an error metric for triangle strips during simplification (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos0: Vertex positions at time step 0 (float4)
//         pos1: Vertex positions at time step 1 (float4)
//         err: Error metric output (float*)
// bounds: Each triangle strip is defined by a sequence of indices, with each index corresponding to a vertex in pos0 and pos1
// launch: Each thread processes one vertex position

__device__ float distanceSquared(float4 p0, float4 p1) {
    return (p0.x - p1.x) * (p0.x - p1.x) + (p0.y - p1.y) * (p0.y - p1.y) + (p0.z - p1.z) * (p0.z - p1.z);
}

extern "C" __global__ void kernel_entry(float4* pos0, float4* pos1, float* err, int numVertices) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < numVertices) {
        err[idx] = distanceSquared(pos0[idx], pos1[idx]);  // Removed atomicAdd
    }
}

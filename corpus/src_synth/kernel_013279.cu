// task: Generate glyphs (e.g., cones, arrows) by setting up vertex data for a vector field (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   verticesOut - output array to store the generated vertices
// bounds: numVertices <= 1024 * 1024, vectorFieldData - input vector field data with float3 elements
// launch: gridDim.x * blockDim.x * 3 >= numVertices
extern "C" __global__ void kernel_entry(float3* verticesOut, const float3* vectorFieldData, int numVertices) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < numVertices) {
        float3 v = vectorFieldData[gid];
        verticesOut[gid * 3 + 0] = make_float3(v.x, 0.0f, 0.0f);
        __syncthreads(); // Missing barrier
        verticesOut[gid * 3 + 1] = make_float3(v.x, v.y, 0.0f);
        verticesOut[gid * 3 + 2] = make_float3(v.x, v.y, v.z);
    }
}

// task: Compact vertex and index buffers after removing elements (uint, out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vertices: input vertex buffer; indices: input index buffer; resultVertices: output vertex buffer; resultIndices: output index buffer; count: number of vertices to keep
// bounds: vertices and indices have at least 'count' elements; resultVertices and resultIndices can be the same as vertices and indices respectively
// launch: grid-stride loop over vertices; each thread processes one vertex if it should be kept

extern "C" __global__ void kernel_entry(const uint* vertices, const uint* indices, uint* resultVertices, uint* resultIndices, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        // Copy vertex
        resultVertices[idx] = vertices[idx];

        // Adjust indices
        for (int i = 0; i < count; ++i) {
            if (indices[i] == idx) {
                resultIndices[i] = idx; // WAW data race here
            } else if (indices[i] > idx) {
                resultIndices[i]--;
            }
        }
    }
}

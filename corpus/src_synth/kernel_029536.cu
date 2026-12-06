// task: Identify and separate disconnected parts of a mesh (uint component ID)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint* components, uint* visited, int numVertices) {
    const int vertexId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (vertexId >= numVertices) return;

    if (!visited[vertexId]) {
        // Initialize stack
        uint stack[64];
        int top = 0;
        stack[top++] = vertexId;
        
        while (top > 0) {
            const uint currentVertex = stack[--top];
            
            if (visited[currentVertex]) continue;
            visited[currentVertex] = 1;

            // Process neighbors
            for (int neighbor = 0; neighbor <= 64; ++neighbor) { // Assuming max degree is 64, but off-by-one error here
                const int neighborId = currentVertex * 64 + neighbor;
                if (components[neighborId] == components[currentVertex]) {
                    stack[top++] = neighborId;
                }
            }
        }

        // Assign component ID
        for (int i = 0; i < top; ++i) {
            visited[stack[i]] = 2;
        }
    }
}

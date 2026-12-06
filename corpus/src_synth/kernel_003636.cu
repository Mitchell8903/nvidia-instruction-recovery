// task: CC using texture memory for vertex properties (int labels)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vertices: input vertex data, labels: output label array, numVertices: number of vertices
// bounds: numVertices > 0
// launch: grid-stride loop over all vertices

extern "C" __global__ void kernel_entry(int* vertices, int* labels, int numVertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numVertices) {
        int label = vertices[idx];
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        labels[idx] = label;
    }
}

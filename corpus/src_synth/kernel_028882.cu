// task: Orient 2D polygon vertices counter-clockwise (float, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vertices - float pointer to the array of 2D polygon vertices
// bounds: vertices is a valid pointer with at least size * 2 elements
// launch: threads per block, blocks per grid as needed for the vertex count

extern "C" __global__ void kernel_entry(float* vertices, int vertex_count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= vertex_count / 2) return; // Each thread processes two indices
    
    float x0 = vertices[index * 4];
    float y0 = vertices[index * 4 + 1];
    float x1 = vertices[(index * 2 + 1) * 4];
    float y1 = vertices[(index * 2 + 1) * 4 + 1];
    
    if (y0 > y1) {
        float tmp_x = x0;
        float tmp_y = y0;
        x0 = x1;
        y0 = y1;
        x1 = tmp_x;
        y1 = tmp_y;
    }
    
    vertices[index * 4 + 2] = x0; // OOB write: shifted by +2
    vertices[index * 4 + 3] = y0;
    vertices[(index * 2 + 1) * 4 + 2] = x1;
    vertices[(index * 2 + 1) * 4 + 3] = y1;
}

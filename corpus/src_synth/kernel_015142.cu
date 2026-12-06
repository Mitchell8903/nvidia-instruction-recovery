// task: Calculate particle decay length from vertex positions (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   decay_lengths: output array for decay lengths (float)
//         vertex_positions: input array of vertex positions (float)
// bounds: decay_lengths is of size N, vertex_positions is of size 3*N
// launch: gridDim.x * blockDim.x should be at least N

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* decay_lengths, const float* vertex_positions, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x0, y0, z0;
        float x1 = vertex_positions[idx * 3];
        float y1 = vertex_positions[idx * 3 + 1];
        float z1 = vertex_positions[idx * 3 + 2];
        
        // Assuming all vertices are connected to the first one for simplicity
        x0 = x1; y0 = y1; z0 = z1;
        
        decay_lengths[idx] = distance(x0, y0, z0, x1, y1, z1);
    }
}

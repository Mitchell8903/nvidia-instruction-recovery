// task: Generate an index buffer for a grid of quads (uint)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: width of the grid in quads
// bounds: gridWidth > 0
// launch: dynamic grid and block sizes, no shared memory needed

extern "C" __global__ void kernel_entry(uint* indexBuffer, uint gridWidth) {
    const long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIndex < gridWidth * gridWidth) {
        int row = globalIndex / gridWidth;
        int col = globalIndex % gridWidth;
        
        // Calculate the quad indices
        int quadIndex0 = row * gridWidth + col;
        int quadIndex1 = quadIndex0 + 1;
        int quadIndex2 = quadIndex0 + gridWidth;
        int quadIndex3 = quadIndex2 + 1;
        
        // Store the quad indices in the buffer
        indexBuffer[globalIndex * 4] = quadIndex0;
        __syncthreads(); // Remove this line to introduce a RAW race
        indexBuffer[globalIndex * 4 + 1] = quadIndex1;
        indexBuffer[globalIndex * 4 + 2] = quadIndex2;
        indexBuffer[globalIndex * 4 + 3] = quadIndex3;
    }
}

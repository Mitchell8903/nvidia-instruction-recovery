// task: Simulate detector response to particle energy deposition (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   energyDepositions: input array of float representing energy deposited at each pixel
// bounds: energyDepositions is always a 2D array with dimensions [rows][cols]
// launch: grid.x * blockDim.x >= rows, grid.y * blockDim.y >= cols

extern "C" __global__ void kernel_entry(float* energyDepositions, float* response, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        float energy = energyDepositions[row * cols + col];
        // Simulate response based on energy deposition
        float resp = 0.5f * energy; // Example response function

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

        response[row * cols + col] = resp;
    }
}

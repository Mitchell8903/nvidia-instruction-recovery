// task: Voxel grid downsampling by averaging point coordinates (float3, atomicAdd for sum)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float3* - input voxel grid, output: float3* - output voxel grid, gridSize: int - dimensions of the input grid
// bounds: gridSize > 0 and is a power of two for simplicity
// launch: threadsPerBlock = (16, 16, 1), blocksPerGrid = ((gridSize + 15) / 16, (gridSize + 15) / 16, 1)

__device__ float3 average(float3 a, float3 b) {
    return make_float3((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, (a.z + b.z) * 0.5f);
}

extern "C" __global__ void kernel_entry(float3* input, float3* output, int gridSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridSize * gridSize) {
        float3 sum = make_float3(0.0f, 0.0f, 0.0f);
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                long long neighborIdx = idx + (long long)dx * gridSize + (long long)dy;
                if (neighborIdx >= 0 && neighborIdx < gridSize * gridSize) { // Vulnerability: dropped boundary check
                    sum = average(sum, input[neighborIdx]);
                }
            }
        }
        output[idx] = sum;
    }
}

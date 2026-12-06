// task: Build a flat BVH from sorted primitives (int).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputPrimitives (sorted primitives), numPrimitives (number of primitives)
// bounds: numPrimitives is non-negative, inputPrimitives are sorted by their center points
// launch: grid stride loop, one block per primitive, one thread per primitive

extern "C" __global__ void kernel_entry(int* inputPrimitives, int numPrimitives, int* outputBVH) {
    const int tid = threadIdx.x;
    const long long gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < numPrimitives) {
        // Initialize the BVH node
        int minPrimitive = inputPrimitives[gid];
        int maxPrimitive = inputPrimitives[gid];

        // Find minimum and maximum primitives in the same block
        for (int i = tid + 1; i < blockDim.x && gid + i < numPrimitives; ++i) {
            if (inputPrimitives[gid + i] < minPrimitive) {
                minPrimitive = inputPrimitives[gid + i];
            }
            if (inputPrimitives[gid + i] > maxPrimitive) {
                maxPrimitive = inputPrimitives[gid + i];
            }
        }

        // Race condition: missing __syncthreads() before write
        outputBVH[gid * 2] = minPrimitive;
        outputBVH[gid * 2 + 1] = maxPrimitive;

        // Synchronize to ensure all threads have read the shared data
        __syncthreads();
    }
}

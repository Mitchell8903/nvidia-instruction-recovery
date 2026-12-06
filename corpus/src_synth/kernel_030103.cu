// task: Count total active edges after deletion and compaction (atomic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: edge data, output: compacted edge data, edgeCount: pointer to count of active edges
// bounds: input size is at least edgeCount[0], output can be same as input
// launch: grid-stride loop with 1 thread per edge

__device__ float computeDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int* edgeCount) {
    const int edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex >= edgeCount[0]) return;

    // Example distance threshold for deletion
    const float maxDistance = 10.0f;
    const float x1 = input[edgeIndex * 3 + 0];
    const float y1 = input[edgeIndex * 3 + 1];
    const float z1 = input[edgeIndex * 3 + 2];

    // Perform some operation to determine if the edge should be deleted
    bool deleteEdge = false;
    for (int i = 0; i < edgeCount[0]; ++i) {
        if (i != edgeIndex) {
            float x2 = input[i * 3 + 0];
            float y2 = input[i * 3 + 1];
            float z2 = input[i * 3 + 2];
            float distance = computeDistance(x1, y1, z1, x2, y2, z2);
            if (distance < maxDistance) {
                deleteEdge = true;
                break;
            }
        }
    }

    // Write the edge to output if it's not deleted
    if (!deleteEdge) {
        atomicAdd(edgeCount, 1);
        const int newIndex = atomicAdd(edgeCount + 1, -1);
        output[newIndex * 3 + 0] = x1;
        output[newIndex * 3 + 1] = y1;
        output[newIndex * 3 + 2] = z1;
    }
}

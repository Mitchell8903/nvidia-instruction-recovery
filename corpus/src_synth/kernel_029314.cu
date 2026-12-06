// task: Classify points into ground/vegetation/building using simple height and normal features (float3, float3 normal, rule-based)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: input point positions (float3)
//         normals: input point normals (float3)
//         heights: input point heights (float)
//         ground_threshold: height threshold for classifying as ground (float)
//         output_labels: output labels (char), 0=ground, 1=vegetation, 2=building
// bounds: points, normals, heights are aligned and of equal length
// launch: at least one block per point

extern "C" __global__ void kernel_entry(
    float3* points,
    float3* normals,
    float* heights,
    float ground_threshold,
    char* output_labels) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check
    // if (idx >= gridDim.x * blockDim.x) {
    //     return;
    // }

    float height = heights[idx];
    if (height < ground_threshold) {
        output_labels[idx] = 0; // Ground
    } else {
        // Simple heuristic for vegetation and building classification
        float3 normal = normals[idx];
        if (normal.y > 0.5f) {
            output_labels[idx] = 1; // Vegetation
        } else {
            output_labels[idx] = 2; // Building
        }
    }

    __syncthreads(); // Ensure all writes are visible to other threads in the block
}

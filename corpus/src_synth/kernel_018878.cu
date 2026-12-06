// task: Extract features like 'elongation' from a segmented region's principal axes (`float` output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seg_axis0: float4* - Pointer to device array of 3D vectors representing axis 0 of each segment
//         seg_axis1: float4* - Pointer to device array of 3D vectors representing axis 1 of each segment
//         elongation: float* - Pointer to device array where the computed elongation will be stored
// bounds: Each segment's axis vectors are normalized (length = 1)
// launch: Grid-stride loop over segments, block size is arbitrary

__device__ float dotProduct(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(const float4* seg_axis0, const float4* seg_axis1, float* elongation, int num_segments) {
    long long segment_idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (segment_idx >= num_segments) return;  // Removed bounds guard

    // Calculate the dot product of axis0 and axis1
    float dot_prod = dotProduct(seg_axis0[segment_idx], seg_axis1[segment_idx]);

    // Elongation is the cosine of the angle between the two axes
    elongation[segment_idx + 1] = dot_prod;  // Shifted write index by +1
}

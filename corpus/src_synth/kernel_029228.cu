// task: Filter points whose normals point away from a specific direction (float3 normals, dot product check)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n_points - number of points
//         normals  - input array of float3 normals
//         direction- input float3 direction to compare against
//         mask     - output char array indicating which points pass the filter
// bounds: n_points > 0, normals and mask are valid for [0, n_points)
// launch: at least one block per point

extern "C" __global__ void kernel_entry(int n_points, float3* normals, float3 direction, char* mask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float3 normal = normals[idx];
    float dot_product = normal.x * direction.x + normal.y * direction.y + normal.z * direction.z;
    
    mask[idx] = dot_product < 0 ? 1 : 0;
}

// task: Compute angular distance between point normals (float3 normals, `acos(dot(n1, n2))`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n1: pointer to float3 normal 1 array
//         n2: pointer to float3 normal 2 array
//         out: pointer to output array for angular distances
// bounds: n1 and n2 arrays are at least size (gridDim.x * blockDim.x)
// launch: gridDim.x * blockDim.x must be a multiple of the number of elements in n1 and n2

extern "C" __global__ void kernel_entry(float3* n1, float3* n2, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float3 norm1 = n1[idx];
        float3 norm2 = n2[idx];

        // Ensure norms are unit vectors
        float len1 = sqrt(norm1.x * norm1.x + norm1.y * norm1.y + norm1.z * norm1.z);
        float len2 = sqrt(norm2.x * norm2.x + norm2.y * norm2.y + norm2.z * norm2.z);

        if (len1 != 0.0f && len2 != 0.0f) {
            norm1.x /= len1;
            norm1.y /= len1;
            norm1.z /= len1;

            norm2.x /= len2;
            norm2.y /= len2;
            norm2.z /= len2;

            float dotProd = norm1.x * norm2.x + norm1.y * norm2.y + norm1.z * norm2.z;
            // Clamp dot product to avoid numerical instability
            dotProd = max(-1.0f, min(1.0f, dotProd));
            
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

            out[idx] = acos(dotProd);
        } else {
            out[idx] = 0.0f; // If either normal is zero, distance is zero
        }
    }
}

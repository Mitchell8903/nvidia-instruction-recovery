// task: Refit BVH internal node AABBs from children (float3 child_AABBs, in-place).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   child_AABBs: float[6] array of child AABBs in [min_x, min_y, min_z, max_x, max_y, max_z] format
// bounds: child_AABBs is a valid 2x3 matrix (6 elements)
// launch: 1 block with 6 threads

extern "C" __global__ void kernel_entry(float* child_AABBs) {
    int index = threadIdx.x;
    
    if (index < 6) {
        // Initialize shared memory
        __shared__ float shared_min[3];
        __shared__ float shared_max[3];

        // Load data into shared memory
        shared_min[index / 3] = child_AABBs[index * 2];  // No change here
        shared_max[index / 3] = child_AABBs[index * 2 + 1];  // No change here

        // Synchronize threads to ensure all data is loaded
        __syncthreads();

        // Compute minimum and maximum values across the block
        float min_val = shared_min[index % 3];
        float max_val = shared_max[index % 3];
        
        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            if (index < i) {
                min_val = fminf(min_val, shared_min[(index + i) % 3]);
                max_val = fmaxf(max_val, shared_max[(index + i) % 3]);
            }
            __syncthreads();
        }

        // Write the results back to global memory
        if (index < 3) {
            child_AABBs[index * 2] = min_val;
            child_AABBs[index * 2 + 1] = max_val;
        } else {
            child_AABBs[index * 2] = child_AABBs[(index - 3) * 2];  // Out-of-bounds read
            child_AABBs[index * 2 + 1] = child_AABBs[(index - 3) * 2 + 1];  // Out-of-bounds read
        }
    }
}

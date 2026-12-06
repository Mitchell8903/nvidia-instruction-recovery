// task: Perform a block-level mutation of float individuals using a common mask.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   individuals: [inout] Array of float individuals to be mutated.
// bounds: 0 <= idx < gridDim.x * blockDim.x, 0 <= i < sizeof(individual) / sizeof(float)
// launch: blockDim.x >= sizeof(individual) / sizeof(float)

extern "C" __global__ void kernel_entry(float* individuals, const float* mask, int individualSize) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idx = globalIdx * individualSize / sizeof(float);

    if (idx < gridDim.x * blockDim.x * individualSize / sizeof(float)) {
        __shared__ float sharedMask[256];

        // Load mask into shared memory
        int tid = threadIdx.x % 256;
        if (tid < individualSize / sizeof(float)) {
            sharedMask[tid] = mask[tid];
        }
        __syncthreads();

        // Apply mutation using the loaded mask
        for (int i = 0; i < individualSize / sizeof(float); ++i) {
            int elementIdx = idx + i;
            individuals[elementIdx] += sharedMask[i]; // Removed __syncthreads()
        }
    }
}

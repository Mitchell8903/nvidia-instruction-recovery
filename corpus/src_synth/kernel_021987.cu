// task: Perform a fused crossover for float individuals with immediate diversity check.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   parents: pointer to parent individuals, children: pointer to child individuals, diversityThreshold: threshold for diversity check
// bounds: parents and children must be at least size 2*individualSize, diversityThreshold is a float
// launch: grid stride loop over pairs of parents

extern "C" __global__ void kernel_entry(float* parents, float* children, float diversityThreshold) {
    int individualSize = 10; // Example size, should be passed as argument if varying
    int parentIndex = blockIdx.x * blockDim.x + threadIdx.x;
    int childIndex = blockIdx.y * blockDim.y + threadIdx.y;

    if (parentIndex < blockDim.x && childIndex < blockDim.y) {
        for (int i = 0; i < individualSize; ++i) {
            float p1 = parents[parentIndex * individualSize + i];
            float p2 = parents[(parentIndex + 1) * individualSize + i];
            float c1 = children[childIndex * individualSize + i];
            float c2 = children[(childIndex + 1) * individualSize + i];

            // Fused crossover
            if (c1 != p1 || c2 != p2) {
                float temp = c1;
                c1 = c2;
                c2 = temp;

                // Diversity check
                if (abs(c1 - p1) > diversityThreshold || abs(c2 - p2) > diversityThreshold) {
                    c1 = p1;
                    c2 = p2;
                }
            }

            children[(childIndex + 1) * individualSize + i] = c2; // Removed __syncthreads()
            children[childIndex * individualSize + i] = c1;
        }
    }
}

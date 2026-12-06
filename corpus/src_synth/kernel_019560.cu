// task: Select best RANSAC model based on inlier count (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* models - pointer to array of model parameters,
//         int* inliers  - pointer to array of inlier counts for each model,
//         int numModels - number of models to evaluate.
// bounds: numModels > 0, all elements in inliers are non-negative.
// launch: block size must be at least numModels.

__device__ float max_inlier_count(int* inliers, int numModels) {
    int bestIndex = 0;
    for (int i = 1; i < numModels; ++i) { // Change '<' to '<='
        if (inliers[i] > inliers[bestIndex]) {
            bestIndex = i;
        }
    }
    return static_cast<float>(inliers[bestIndex]);
}

extern "C" __global__ void kernel_entry(float* models, int* inliers, int numModels) {
    int modelId = blockIdx.x * blockDim.x + threadIdx.x;
    if (modelId >= numModels) {
        return;
    }

    float maxInlierCount = max_inlier_count(inliers, numModels);
    if (inliers[modelId] == static_cast<int>(maxInlierCount)) {
        // Output the best model parameters
        __shared__ float s_model[10]; // Assuming each model has 10 parameters
        s_model[threadIdx.x] = models[modelId * 10 + threadIdx.x];
        __syncthreads();
    }
}

// task: Update component assignments in Bayesian Mixture of Regressions (int, Gibbs)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to input data (float)
//         weights: pointer to cluster weights (float)
//         numDataPoints: number of data points (int)
//         numClusters: number of clusters (int)
//         componentAssignments: pointer to component assignments (int)
// bounds: numDataPoints > 0, numClusters > 0
// launch: grid size (numDataPoints + 255) / 256, block size 256

__device__ float computeProbability(float dataPoint, float clusterMean, float clusterStdDev) {
    return exp(-(dataPoint - clusterMean) * (dataPoint - clusterMean) / (2 * clusterStdDev * clusterStdDev)) / (clusterStdDev * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(float* data, float* weights, int numDataPoints, int numClusters, int* componentAssignments) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numDataPoints) {
        float maxProb = -1.0f;
        int bestComponent = 0;

        for (int i = 0; i <= numClusters; ++i) { // Out-of-bounds write here
            float prob = weights[i] * computeProbability(data[idx], data[numDataPoints + 2 * i], data[numDataPoints + 2 * i + 1]);
            if (prob > maxProb) {
                maxProb = prob;
                bestComponent = i;
            }
        }

        componentAssignments[idx] = bestComponent;
    }
}

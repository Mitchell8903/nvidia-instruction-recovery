// task: GMM-EM: E-step: Compute multivariate Gaussian PDF for each double point
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - double* to array of points [numPoints * dim]
//         means - double* to array of cluster means [numClusters * dim]
//         covars - double* to array of cluster covariance matrices [numClusters * dim * dim]
//         weights - float* to array of cluster weights [numClusters]
//         numPoints - int, number of points
//         numClusters - int, number of clusters
//         dim - int, dimensionality of the points
// bounds: 0 <= i < numPoints
//         0 <= j < numClusters
//         0 <= k < dim
// launch: <numBlocks> x <numThreads>

extern "C" __global__ void kernel_entry(double* points, double* means, double* covars, float* weights, int numPoints, int numClusters, int dim) {
    const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= numPoints) return;

    double pdf = 0.0;
    for (int clusterIndex = 0; clusterIndex < numClusters; ++clusterIndex) {
        double diffSum = 0.0;
        for (int dimIndex = 0; dimIndex < dim; ++dimIndex) {
            double diff = points[pointIndex * dim + dimIndex] - means[clusterIndex * dim + dimIndex];
            diffSum += diff * diff / covars[(clusterIndex * dim + dimIndex) * dim + dimIndex];
        }
        pdf += weights[clusterIndex] * exp(-0.5 * diffSum);
    }

    // Introduce a WAW data race by writing to the same address without atomicity
    means[pointIndex] = pdf;  // Original: atomicAdd(&means[pointIndex], pdf);
}

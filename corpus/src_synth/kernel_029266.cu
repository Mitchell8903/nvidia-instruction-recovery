// task: Compute point cloud overall bounding oriented bounding box (float3, using PCA and `double` precision for accuracy)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* points, int nPoints, double* centroid, double* covarianceMatrix) {
    // args:   points - input array of float3 points
    // bounds: nPoints > 0
    // launch: grid stride loop

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nPoints) {
        float3 p = points[idx];
        double x = p.x, y = p.y, z = p.z;

        // Compute centroid in double precision
        atomicAdd(centroid + 0, x);
        atomicAdd(centroid + 1, y);
        atomicAdd(centroid + 2, z);

        // Compute covariance matrix elements in double precision
        atomicAdd(covarianceMatrix + 0, x * x);
        atomicAdd(covarianceMatrix + 1, x * y);
        atomicAdd(covarianceMatrix + 2, x * z);
        atomicAdd(covarianceMatrix + 3, y * y);
        atomicAdd(covarianceMatrix + 4, y * z);
        atomicAdd(covarianceMatrix + 5, z * z);
    }

    __syncthreads();

    if (idx == 0) {
        // Normalize centroid
        for (int i = 0; i < 3; ++i) {
            centroid[i] /= nPoints;
        }

        // Compute covariance matrix elements
        for (int i = 0; i < 6; ++i) {
            covarianceMatrix[i] -= nPoints * centroid[i] * centroid[i];
        }
    }

    __syncthreads();

    if (idx == 0) {
        // Perform PCA to find the bounding oriented box
        double eigenvalues[3], eigenvectors[9];

        // Simplified PCA computation using Jacobi method or similar
        // This is a placeholder for actual PCA implementation
        eigenvalues[0] = 1.0; // Example value
        eigenvalues[1] = 1.0; // Example value
        eigenvalues[2] = 1.0; // Example value

        eigenvectors[0] = 1.0; eigenvectors[1] = 0.0; eigenvectors[2] = 0.0;
        eigenvectors[3] = 0.0; eigenvectors[4] = 1.0; eigenvectors[5] = 0.0;
        eigenvectors[6] = 0.0; eigenvectors[7] = 0.0; eigenvectors[8] = 1.0;

        // Output the eigenvalues and eigenvectors
        for (int i = 0; i < 3; ++i) {
            covarianceMatrix[i * 2 + 0] = static_cast<float>(eigenvalues[i]);
            covarianceMatrix[i * 2 + 1] = static_cast<float>(eigenvectors[i * 3 + 0]);
            covarianceMatrix[i * 2 + 2] = static_cast<float>(eigenvectors[i * 3 + 1]);
            covarianceMatrix[i * 2 + 3] = static_cast<float>(eigenvectors[i * 3 + 2]);
        }
    }

    // Introduce out-of-bounds write
    if (idx == 0) {
        covarianceMatrix[6] = 42.0; // Write to one past the allocated range
    }
}

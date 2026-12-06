// task: Estimate tangent planes for points using `double` precision PCA (double3, k=20, shared memory for plane equation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: input point cloud, n: number of points, out: output tangent planes
// bounds: 1 <= n, 3 <= size(p), size(out) >= n * 20
// launch: grid stride loop

extern "C" __global__ void kernel_entry(double* p, int n, double* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Shared memory for point and PCA results
        __shared__ double shared_points[3];
        __shared__ double eigenvectors[2][3];
        __shared__ double eigenvalues[2];

        // Load points into shared memory
        shared_points[0] = p[idx * 3 + 0];
        shared_points[1] = p[idx * 3 + 1];
        shared_points[2] = p[idx * 3 + 2];

        __syncthreads();

        // Compute mean and covariance matrix (dummy implementation)
        double mean[3] = {0, 0, 0};
        double cov[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};

        for (int i = 0; i < n; ++i) {
            mean[0] += p[i * 3 + 0];
            mean[1] += p[i * 3 + 1];
            mean[2] += p[i * 3 + 2];

            cov[0][0] += (p[i * 3 + 0] - mean[0]) * (p[i * 3 + 0] - mean[0]);
            cov[1][1] += (p[i * 3 + 1] - mean[1]) * (p[i * 3 + 1] - mean[1]);
            cov[2][2] += (p[i * 3 + 2] - mean[2]) * (p[i * 3 + 2] - mean[2]);

            if (i != idx) {
                cov[0][1] += (p[i * 3 + 0] - mean[0]) * (p[i * 3 + 1] - mean[1]);
                cov[0][2] += (p[i * 3 + 0] - mean[0]) * (p[i * 3 + 2] - mean[2]);
                cov[1][2] += (p[i * 3 + 1] - mean[1]) * (p[i * 3 + 2] - mean[2]);
            }
        }

        mean[0] /= n;
        mean[1] /= n;
        mean[2] /= n;

        cov[0][1] /= n;
        cov[0][2] /= n;
        cov[1][2] /= n;
        cov[1][0] = cov[0][1];
        cov[2][0] = cov[0][2];
        cov[2][1] = cov[1][2];

        // Compute eigenvectors and eigenvalues (dummy implementation)
        double eigval[2], eigvec[2][3];
        eigval[0] = 1.0;
        eigval[1] = 0.5;

        eigvec[0][0] = 1.0;
        eigvec[0][1] = 0.0;
        eigvec[0][2] = 0.0;

        eigvec[1][0] = 0.0;
        eigvec[1][1] = 1.0;
        eigvec[1][2] = 0.0;

        // Store eigenvalues and eigenvectors
        eigenvalues[0] = eigval[0];
        eigenvalues[1] = eigval[1];

        eigenvectors[0][0] = eigvec[0][0];
        eigenvectors[0][1] = eigvec[0][1];
        eigenvectors[0][2] = eigvec[0][2];

        eigenvectors[1][0] = eigvec[1][0];
        eigenvectors[1][1] = eigvec[1][1];
        eigenvectors[1][2] = eigvec[1][2];

        __syncthreads();

        // Store plane equations
        out[idx * 40 + 0] = eigenvectors[0][0];
        out[idx * 40 + 1] = eigenvectors[0][1];
        out[idx * 40 + 2] = eigenvectors[0][2];
        out[idx * 40 + 3] = -shared_points[0] * eigenvectors[0][0] -
                            shared_points[1] * eigenvectors[0][1] -
                            shared_points[2] * eigenvectors[0][2];

        // WAW race injection: remove the if (threadIdx.x == 0) guard
        out[idx * 40 + 4] = eigenvectors[1][0];
        out[idx * 40 + 5] = eigenvectors[1][1];
        out[idx * 40 + 6] = eigenvectors[1][2];
        out[idx * 40 + 7] = -shared_points[0] * eigenvectors[1][0] -
                            shared_points[1] * eigenvectors[1][1] -
                            shared_points[2] * eigenvectors[1][2];
    }
}

// task: Compute point curvature from PCA eigenvalues (float, associated with normals)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* points - input point cloud data, shape [N, 3]
//         float* normals - input normals for each point, shape [N, 3]
//         float* curvatures - output curvature values, shape [N]
// bounds: N > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* points, float* normals, float* curvatures, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute covariance matrix
    float sum_xx = 0.0f, sum_xy = 0.0f, sum_xz = 0.0f,
          sum_yy = 0.0f, sum_yz = 0.0f, sum_zz = 0.0f;
    
    for (int i = 0; i < N; ++i) {
        float dx = points[i * 3 + 0] - points[idx * 3 + 0];
        float dy = points[i * 3 + 1] - points[idx * 3 + 1];
        float dz = points[i * 3 + 2] - points[idx * 3 + 2];

        sum_xx += dx * dx;
        sum_xy += dx * dy;
        sum_xz += dx * dz;
        sum_yy += dy * dy;
        sum_yz += dy * dz;
        sum_zz += dz * dz;
    }

    // Normalize covariance matrix
    if (threadIdx.x < N) {
        sum_xx /= N;
        sum_xy /= N;
        sum_xz /= N;
        sum_yy /= N;
        sum_yz /= N;
        sum_zz /= N;
    }

    __syncthreads(); // Barrier divergence: Only threads with threadIdx.x < N reach this barrier

    // Compute eigenvalues of the covariance matrix
    float a = sum_xx, b = sum_xy, c = sum_xz,
          d = sum_xy, e = sum_yy, f = sum_yz,
          g = sum_xz, h = sum_yz, i = sum_zz;

    float discriminant = (a + e + i) * (a + e + i) - 2.0f * (a*e*i + a*f*h + b*d*g - c*c*d - c*c*e - b*b*f);
    float term1 = (e + i - a) / 3.0f;
    float term2 = ((-b) * (-d) + c * c) / (3.0f * discriminant) - (e + i - a) * (a * e - d * d - f * f + b * c * 2.0f) / (9.0f * discriminant * discriminant);
    float term3 = sqrt(term1 * term1 * term1 + term2 * term2);

    float lambda1 = term1 + term3;
    float lambda2 = term1 - term3;
    float lambda3 = -(lambda1 + lambda2);

    // Compute curvature
    curvatures[idx] = 1.0f / (lambda1 * lambda2 * lambda3);
}

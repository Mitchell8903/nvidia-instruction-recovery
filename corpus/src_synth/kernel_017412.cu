// task: Convert N rotation matrices to quaternions (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   rotMatrices - input double 4x4 matrices
// bounds: rotMatrices is a pointer to a 2D array of doubles with dimensions [N][16]
// launch: gridDim.x * blockDim.x >= N, where N is the number of rotation matrices

__device__ void matrixToQuaternion(const double* mat, double* quat) {
    double tr = mat[0] + mat[5] + mat[10];
    if (tr > 0.0) {
        double s = sqrt(tr + 1.0);
        quat[3] = s * 0.5;
        s = 0.5 / s;
        quat[0] = (mat[9] - mat[6]) * s; // Removed __syncthreads()
        quat[1] = (mat[2] - mat[8]) * s;
        quat[2] = (mat[4] - mat[1]) * s;
    } else if ((mat[0] > mat[5]) && (mat[0] > mat[10])) {
        double s = sqrt(1.0 + 2.0 * mat[0] - mat[5] - mat[10]);
        quat[3] = (mat[9] - mat[6]) / s;
        s *= 0.5;
        quat[0] = 0.5 * s;
        quat[1] = (mat[4] + mat[1]) / s; // Removed __syncthreads()
        quat[2] = (mat[2] + mat[8]) / s;
    } else if (mat[5] > mat[10]) {
        double s = sqrt(1.0 + 2.0 * mat[5] - mat[0] - mat[10]);
        quat[3] = (mat[2] - mat[8]) / s;
        s *= 0.5;
        quat[0] = (mat[4] + mat[1]) / s; // Removed __syncthreads()
        quat[1] = 0.5 * s;
        quat[2] = (mat[6] + mat[9]) / s;
    } else {
        double s = sqrt(1.0 + 2.0 * mat[10] - mat[0] - mat[5]);
        quat[3] = (mat[4] - mat[1]) / s; // Removed __syncthreads()
        s *= 0.5;
        quat[0] = (mat[6] + mat[9]) / s;
        quat[1] = (mat[2] + mat[8]) / s;
        quat[2] = 0.5 * s; // Removed __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(double* rotMatrices, double* quaternions, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        matrixToQuaternion(rotMatrices + 16 * index, quaternions + 4 * index);
    }
}

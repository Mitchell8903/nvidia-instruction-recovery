// task: Compute forward kinematics for 7-DOF manipulator (double, constant memory DH parameters).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q1: joint angle 1 [radians], ..., q7: joint angle 7 [radians]
// bounds: 0 <= qi <= 2*pi for all i, where qi are the joint angles
// launch: Each thread computes forward kinematics for a single joint

__device__ void matrixMultiply(const double* A, const double* B, double* C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < 4 && col < 4) {
        C[row * 4 + col] = 0.0;
        for (int k = 0; k < 4; ++k) {
            C[row * 4 + col] += A[row * 4 + k] * B[k * 4 + col];
        }
    }
}

extern "C" __global__ void kernel_entry(const double* dhParams, const double* jointAngles, double* result) {
    int jointIndex = blockIdx.x;
    
    if (jointIndex >= 7) return;

    __shared__ double T[64]; // Assuming max 16x4 transform matrix

    if (threadIdx.x < 4) {
        T[threadIdx.x * 4 + 0] = dhParams[jointIndex * 8];
        T[threadIdx.x * 4 + 1] = dhParams[jointIndex * 8 + 1];
        T[threadIdx.x * 4 + 2] = sin(jointAngles[jointIndex]);
        T[threadIdx.x * 4 + 3] = cos(jointAngles[jointIndex]);
    }
    __syncthreads();

    if (jointIndex == 0) {
        result[0] = T[0];
        result[1] = T[1];
        result[2] = T[2];
        result[3] = T[3];
    } else {
        double temp[4];
        matrixMultiply(T, &result[(jointIndex - 1) * 4], temp);
        if (threadIdx.x < 4) {
            result[jointIndex * 4 + 0] = temp[0];
            result[jointIndex * 4 + 1] = temp[1];
            result[jointIndex * 4 + 2] = temp[2];
            result[jointIndex * 4 + 3] = temp[3];
        }
    }
}

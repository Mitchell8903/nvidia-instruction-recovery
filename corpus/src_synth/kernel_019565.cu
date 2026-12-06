// task: Estimate Homography (4-point DLT, float) from 4 matches.
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1[8]: float, 4 points in image 1 (2 coordinates per point)
// bounds: gridDim.x * blockDim.x = 4, blockDim.y = 1
// launch: 4x1

extern "C" __global__ void kernel_entry(const float* p1, const float* p2, float* H) {
    __shared__ float shared_p1[8];
    __shared__ float shared_p2[8];

    long long idx = threadIdx.x;
    if (idx < 8) {
        shared_p1[idx] = p1[idx];
        shared_p2[idx] = p2[idx];
    }
    __syncthreads();

    float A[9 * 4] = {0};
    float b[9] = {0};

    for (int j = 0; j < 4; ++j) {
        long long i = threadIdx.x + j * blockDim.x;
        if (i < 8) {
            float x1 = shared_p1[i];
            float y1 = shared_p1[i + 4];
            float x2 = shared_p2[i];
            float y2 = shared_p2[i + 4];

            A[0] += x1 * x2;
            A[1] += x1 * y2;
            A[2] += x1;
            A[3] += y1 * x2;
            A[4] += y1 * y2;
            A[5] += y1;
            A[6] += x2;
            A[7] += y2;
            A[8] += 1.0f;

            b[0] -= x1 * x2;
            b[1] -= x1 * y2;
            b[2] -= x1;
            b[3] -= y1 * x2;
            b[4] -= y1 * y2;
            b[5] -= y1;
            b[6] += x2;
            b[7] += y2;
        }
    }

    __syncthreads();

    float det = A[0] * (A[4] * A[8] - A[5] * A[7]) -
                A[1] * (A[3] * A[8] - A[5] * A[6]) +
                A[2] * (A[3] * A[7] - A[4] * A[6]);

    if (det == 0.0f) {
        H[0] = 0.0f;
        H[1] = 0.0f;
        H[2] = 0.0f;
        H[3] = 0.0f;
        H[4] = 0.0f;
        H[5] = 0.0f;
        H[6] = 0.0f;
        H[7] = 0.0f;
        H[8] = 1.0f;
    } else {
        H[0] = (A[4] * A[8] - A[5] * A[7]) / det;
        H[1] = -(A[3] * A[8] - A[5] * A[6]) / det;
        H[2] = (A[3] * A[7] - A[4] * A[6]) / det;
        H[3] = -(A[1] * A[8] - A[2] * A[7]) / det;
        H[4] = (A[0] * A[8] - A[2] * A[6]) / det;
        H[5] = -(A[0] * A[7] - A[1] * A[6]) / det;
        H[6] = -(A[1] * A[5] - A[2] * A[4]) / det;
        H[7] = (A[0] * A[5] - A[2] * A[3]) / det;
        H[8] = -(A[0] * A[4] - A[1] * A[3]) / det;
    }
}

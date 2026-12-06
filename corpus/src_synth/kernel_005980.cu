// task: Batched point addition (P+Q) for NIST P-256 curve using Jacobian coordinates.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pX: x-coordinate of point P, pY: y-coordinate of point P, pZ: z-coordinate of point P,
//         qX: x-coordinate of point Q, qY: y-coordinate of point Q, qZ: z-coordinate of point Q,
//         rX: output x-coordinate, rY: output y-coordinate, rZ: output z-coordinate
// bounds: 1 <= N
// launch: (N/256) * 256 threads in one block; grid-stride loop with shared memory
extern "C" __global__ void kernel_entry(const float* pX, const float* pY, const float* pZ,
                                         const float* qX, const float* qY, const float* qZ,
                                         float* rX, float* rY, float* rZ, int N) {
    extern __shared__ float sP[9];
    extern __shared__ float sQ[9];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= N) {  // Injected out-of-bounds write
        // Load P into shared memory
        sP[tid * 3] = pX[i];
        sP[tid * 3 + 1] = pY[i];
        sP[tid * 3 + 2] = pZ[i];

        // Load Q into shared memory
        sQ[tid * 3] = qX[i];
        sQ[tid * 3 + 1] = qY[i];
        sQ[tid * 3 + 2] = qZ[i];

        __syncthreads();

        // Point addition in Jacobian coordinates
        float lambda = (sP[tid * 3 + 1] - sQ[tid * 3 + 1]) * (sP[tid * 3 + 1] + sQ[tid * 3 + 1]);
        lambda *= (sP[tid * 3] - sQ[tid * 3]) * (sP[tid * 3] + sQ[tid * 3]);
        float mu = 4.0f * (sP[tid * 3] * sP[tid * 3]) * sP[tid * 3 + 2];
        mu += lambda;
        float nu = 8.0f * sQ[tid * 3 + 1] * sQ[tid * 3 + 1] * sQ[tid * 3 + 2];
        nu -= lambda;

        rX[i] = mu * mu - (sQ[tid * 3 + 1] + sP[tid * 3 + 1]) * (sQ[tid * 3 + 1] + sP[tid * 3 + 1]) * sP[tid * 3 + 2];
        rY[i] = 2.0f * lambda * mu - nu;
        rZ[i] = (lambda + mu) * (mu - sP[tid * 3 + 2]);
    }
}

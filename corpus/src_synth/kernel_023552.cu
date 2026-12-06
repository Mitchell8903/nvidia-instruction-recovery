// task: 3D FVM flux calculation using HLLC scheme (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u0: state vector at cell center (double[6])
//        u1: state vector at cell face (double[6])
// bounds: u0, u1 arrays are of size 6
// launch: 2D launch with grid=(nx+1) x (nz+1), block=(1,1)
extern "C" __global__ void kernel_entry(double* u0, double* u1, double* flux) {
    int i = blockIdx.x;
    int k = blockIdx.y;

    if (i >= gridDim.x || k >= gridDim.y) return;

    // HLLC scheme calculations
    double sL, sR, rhoL, rhoR, vL, vR, pL, pR;
    __shared__ double shared_u0[6], shared_u1[6];

    if (threadIdx.x == 0) {
        shared_u0[0] = u0[i + k * gridDim.x * 6];
        shared_u0[1] = u0[i + k * gridDim.x * 6 + 1];
        shared_u0[2] = u0[i + k * gridDim.x * 6 + 2];
        shared_u0[3] = u0[i + k * gridDim.x * 6 + 3];
        shared_u0[4] = u0[i + k * gridDim.x * 6 + 4];
        shared_u0[5] = u0[i + k * gridDim.x * 6 + 5];

        shared_u1[0] = u1[i + k * gridDim.x * 6];
        shared_u1[1] = u1[i + k * gridDim.x * 6 + 1];
        shared_u1[2] = u1[i + k * gridDim.x * 6 + 2];
        shared_u1[3] = u1[i + k * gridDim.x * 6 + 3];
        shared_u1[4] = u1[i + k * gridDim.x * 6 + 4];
        shared_u1[5] = u1[i + k * gridDim.x * 6 + 5];
    }
    __syncthreads();

    rhoL = shared_u0[0];
    vL = shared_u0[1] / rhoL;
    pL = shared_u0[2];

    rhoR = shared_u1[0];
    vR = shared_u1[1] / rhoR;
    pR = shared_u1[2];

    // Compute sL and sR (speeds of the waves)
    double aL = sqrt(shared_u0[5] / rhoL);
    double aR = sqrt(shared_u1[5] / rhoR);

    sL = min(vL - aL, vR - aR);
    sR = max(vL + aL, vR + aR);

    // HLLC flux calculations
    double fL[6], fR[6];
    double f[6];

    for (int j = 0; j < 6; ++j) {
        fL[j] = shared_u0[j];
        fR[j] = shared_u1[j];
    }

    if (sL >= 0) {
        for (int j = 0; j < 6; ++j) {
            flux[i + k * gridDim.x * 6 + j] = sL * fL[j]; // oob write here
        }
    } else if (sR <= 0) {
        for (int j = 0; j < 6; ++j) {
            flux[i + k * gridDim.x * 6 + j] = sR * fR[j];
        }
    } else {
        double gL, gR;
        double rL = pL / (rhoL * aL);
        double rR = pR / (rhoR * aR);

        gL = 1.0 - rL * (vL - sL) / (sL - sR);
        gR = 1.0 + rR * (vR - sR) / (sR - sL);

        for (int j = 0; j < 6; ++j) {
            flux[i + k * gridDim.x * 6 + j] = (gL * fL[j] + gR * fR[j] + rL * rR * (sR * fR[j] - sL * fL[j])) / (gL + gR);
        }
    }
}

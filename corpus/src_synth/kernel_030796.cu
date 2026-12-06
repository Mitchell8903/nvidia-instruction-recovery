// task: FEM 3D element mass matrix assembly using cooperative groups (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   iElem: Element index, mNodes: Number of nodes per element, mVars: Number of variables per node, pMass: Pointer to global mass matrix
// bounds: 0 <= iElem < Total number of elements, 0 <= n < mNodes, 0 <= v < mVars
// launch: blockDim.x >= mNodes * mVars

__device__ double getElementMass(double* pCoords, int mNodes, int mVars) {
    double mass = 0.0;
    for (int n1 = 0; n1 < mNodes; ++n1) {
        for (int v1 = 0; v1 < mVars; ++v1) {
            double x1 = pCoords[n1 * mVars + v1];
            for (int n2 = 0; n2 < mNodes; ++n2) {
                for (int v2 = 0; v2 < mVars; ++v2) {
                    double x2 = pCoords[n2 * mVars + v2];
                    // Example distance calculation
                    double dx = x1 - x2;
                    mass += dx * dx;
                }
            }
        }
    }
    return mass;
}

extern "C" __global__ void kernel_entry(int iElem, int mNodes, int mVars, double* pMass, double* pCoords) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= mNodes * mVars) return;

    int n = idx / mVars;
    int v = idx % mVars;

    __shared__ double sMass[1];
    sMass[threadIdx.x] = getElementMass(pCoords, mNodes, mVars);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&pMass[iElem * mNodes * mVars + n * mVars + v], sMass[0]);
        // Out-of-bounds write
        pMass[iElem * mNodes * mVars + n * mVars + v] += 1.0;
    }
}

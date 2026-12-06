// task: Batched point addition (P+Q) on Weierstrass curve over GF(p), affine coordinates.
// injection_type: safe

// args:   P[3] - x,y,z coordinates of point P, Q[3] - x,y,z coordinates of point Q, p - prime number for GF(p)
// bounds: P and Q must be valid points on the Weierstrass curve over GF(p), p must be a prime number
// launch: One block per batch, with each thread processing one point addition

#include <cuda_runtime.h>

__device__ int modP(int value, int p) {
    return (value % p + p) % p;
}

__device__ bool isOnCurve(int x, int y, int z, int a, int b, int p) {
    __shared__ int lhs[3], rhs[3];
    lhs[0] = modP((x * x) * z - (a * z * z + b * z), p);
    rhs[0] = modP(y * y * z, p);
    return lhs[0] == rhs[0];
}

__device__ void addPoints(int* P, int* Q, int a, int b, int p, int* result) {
    __shared__ int Px, Py, Pz, Qx, Qy, Qz, tempX, tempY, tempZ;
    Px = P[0];
    Py = P[1];
    Pz = P[2];
    Qx = Q[0];
    Qy = Q[1];
    Qz = Q[2];

    int u1 = modP((Qy * Pz) - (Py * Qz), p);
    int s1 = modP((Qx * Pz) - (Px * Qz), p);

    if (u1 == 0 && s1 == 0) {
        result[0] = 0;
        result[1] = 0;
        result[2] = 0;
        return;
    }

    int u2 = modP((s1 * s1), p);
    int v = modP(Px * u2, p);

    tempX = modP(a * Pz * Pz + b * Pz - (v + v) - (u1 * u1), p);
    tempY = modP(u1 * (Px - v) - s1 * Py, p);
    tempZ = modP(s1 * Pz, p);

    result[0] = tempX;
    result[1] = tempY;
    result[2] = tempZ;
}

extern "C" __global__ void kernel_entry(int* points, int a, int b, int p, int* results) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < gridDim.x * blockDim.x) {
        addPoints(points + idx * 6, points + idx * 6 + 3, a, b, p, results + idx * 3);
    }
}

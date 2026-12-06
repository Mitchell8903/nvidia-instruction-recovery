// task: Evaluate a 3D magnetic field from a single current element (float, Biot-Savart law `dB = (mu0 I / 4pi) * (dL x r) / r^3`)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *B, const float *r, const float *I, const float *dL, int numElements) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numElements) return;

    float x = r[3*i];
    float y = r[3*i+1];
    float z = r[3*i+2];

    float Ix = I[i]; // OOB READ: change this to I[i+1]
    float Iy = I[i];
    float Iz = I[i];

    float dx = dL[3*i];
    float dy = dL[3*i+1];
    float dz = dL[3*i+2];

    float rx = x - 0;
    float ry = y - 0;
    float rz = z - 0;

    float r2 = rx*rx + ry*ry + rz*rz;
    if (r2 <= 1e-6) {
        B[3*i] = 0;
        B[3*i+1] = 0;
        B[3*i+2] = 0;
        return;
    }

    float r3 = r2 * sqrt(r2);
    float mu0 = 4.0f * 3.141592653589793f * 1e-7f;

    float bx = (mu0 * Ix / (4.0f * 3.141592653589793f)) * ((ry*dz - rz*dy) / r3);
    float by = (mu0 * Iy / (4.0f * 3.141592653589793f)) * ((rz*dx - rx*dz) / r3);
    float bz = (mu0 * Iz / (4.0f * 3.141592653589793f)) * ((rx*dy - ry*dx) / r3);

    B[3*i] += bx;
    B[3*i+1] += by;
    B[3*i+2] += bz;
}

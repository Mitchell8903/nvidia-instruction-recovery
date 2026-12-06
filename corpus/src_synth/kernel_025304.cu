// task: General: Convert coordinates from spherical to Cartesian (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r: radius, theta: azimuthal angle in radians, phi: polar angle in radians
// bounds: r >= 0, 0 <= theta <= 2*pi, 0 <= phi <= pi
// launch: (1, 1, 1)
extern "C" __global__ void kernel_entry(float* outputX, float* outputY, float* outputZ,
                                        const float* inputR, const float* inputTheta, const float* inputPhi,
                                        int numPoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float r = inputR[idx];
    float theta = inputTheta[idx];
    float phi = inputPhi[idx];

    __shared__ float sharedR, sharedTheta, sharedPhi;
    sharedR = r;
    // removed __syncthreads()
    sharedTheta = theta;
    sharedPhi = phi;

    float x = sharedR * sin(sharedPhi) * cos(sharedTheta);
    float y = sharedR * sin(sharedPhi) * sin(sharedTheta);
    float z = sharedR * cos(sharedPhi);

    outputX[idx] = x;
    outputY[idx] = y;
    outputZ[idx] = z;
}

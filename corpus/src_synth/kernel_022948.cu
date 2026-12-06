// task: Apply clamping boundary conditions (double) to positions and also to particle velocities.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* pos - positions of particles
//         double* vel - velocities of particles
//         int     numParticles - number of particles
//         double  minPos - minimum position value
//         double  maxPos - maximum position value
//         double  minVel - minimum velocity value
//         double  maxVel - maximum velocity value
// bounds: numParticles > 0, minPos <= maxPos, minVel <= maxVel
// launch: grid-stride loop, block size must be 1

__device__ void clamp(double& val, double minVal, double maxVal) {
    if (val < minVal) val = minVal;
    else if (val > maxVal) val = maxVal;
}

extern "C" __global__ void kernel_entry(double* pos, double* vel, int numParticles, double minPos, double maxPos, double minVel, double maxVel) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= static_cast<long long>(numParticles)) {  // Out-of-bounds write: change '<' to '<='
        clamp(pos[idx], minPos, maxPos);
        clamp(vel[idx], minVel, maxVel);
    }
}

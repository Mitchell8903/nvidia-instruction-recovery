// task: Evaluate a specific step of a Fast Multipole Method (FMM) (float, compute multipole expansions)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   srcPos - (float*): source positions in 3D space
//         srcChg - (float*): source charges
//         dstPos - (const float*): destination positions in 3D space
//         dstPot - (float*): output potential values at destination points
// bounds: srcPos and dstPos must have at least 'numSrc' and 'numDst' elements respectively
// launch: Kernel should be launched with grid size of ((numDst + blockDim.x - 1) / blockDim.x, 1)
extern "C" __global__ void kernel_entry(const float* srcPos, const float* srcChg, const float* dstPos, float* dstPot, int numSrc, int numDst) {
    int dstIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= numDst) return;

    float pot = 0.0f;
    for (int i = 0; i <= numSrc; ++i) { // Change: remove bounds guard
        float dx = srcPos[i*3 + 0] - dstPos[dstIdx*3 + 0]; // Change: no shift
        float dy = srcPos[i*3 + 1] - dstPos[dstIdx*3 + 1];
        float dz = srcPos[i*3 + 2] - dstPos[dstIdx*3 + 2];
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 > 0.0f) {
            pot += srcChg[i] / sqrt(r2);
        }
    }

    dstPot[dstIdx] = pot;
}

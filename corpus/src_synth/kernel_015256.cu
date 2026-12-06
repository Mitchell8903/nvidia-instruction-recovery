// task: Calculate `float` stellar metallicity from abundance tables (`texture memory`).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *metallicity : output array for stellar metallicities
// bounds: nstars >= 1, nabundances >= 1
// launch: grid-stride loop over stars

__device__ float interpolate(float x, float x0, float y0, float x1, float y1) {
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
}

extern "C" __global__ void kernel_entry(float *metallicity,
                                         const float *abundances,
                                         const float *logA,
                                         int nstars,
                                         int nabundances) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nstars) {
        float z = 0.0f;
        for (int j = 1; j <= nabundances - 2; ++j) { // Change from < to <=
            if (logA[j] <= abundances[i]) {
                continue;
            }
            const int idx = max(0, j - 2);
            const float y0 = logA[idx];
            const float y1 = logA[idx + 1]; // Change from idx+1 to idx+2
            const float x0 = abundances[idx];
            const float x1 = abundances[idx + 1];
            z += interpolate(abundances[i], x0, y0, x1, y1);
        }
        metallicity[i] = z;
    }
}

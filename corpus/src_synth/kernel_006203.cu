// task: Compute stress tensor components for a material point (float, velocity gradient input)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   V[9] - velocity gradient matrix (3x3), s[6] - output stress tensor components
// bounds: V must be a 3x3 matrix, s must have at least 6 elements
// launch: 1D grid of blocks, each processing one element of the input array

__device__ float dev_von_mises(float s11, float s22, float s33, float s12, float s23, float s13) {
    return sqrt(0.5 * ((s11 - s22) * (s11 - s22) + 4 * s12 * s12 + (s22 - s33) * (s22 - s33) + 4 * s23 * s23 + (s33 - s11) * (s33 - s11) + 4 * s13 * s13));
}

extern "C" __global__ void kernel_entry(float* V, float* s, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float v00 = V[idx * 9];
    float v01 = V[idx * 9 + 1];
    float v02 = V[idx * 9 + 2];
    float v10 = V[idx * 9 + 3];
    float v11 = V[idx * 9 + 4];
    float v12 = V[idx * 9 + 5];
    float v20 = V[idx * 9 + 6];
    float v21 = V[idx * 9 + 7];
    float v22 = V[idx * 9 + 8];

    float dev_sxx = 2 * (v00 - v11) / 3;
    float dev_syy = 2 * (v11 - v22) / 3;
    float dev_szz = 2 * (v22 - v00) / 3;
    float dev_sxy = 4 * v01 / 3;
    float dev_syz = 4 * v12 / 3;
    float dev_szx = 4 * v20 / 3;

    s[idx * 6] = dev_sxx;
    s[idx * 6 + 1] = dev_syy;
    s[idx * 6 + 2] = dev_szz;
    s[idx * 6 + 3] = dev_sxy;
    s[idx * 6 + 4] = dev_syz;
    s[idx * 6 + 5] = dev_szx;

    float von_mises_stress = dev_von_mises(dev_sxx, dev_syy, dev_szz, dev_sxy, dev_syz, dev_szx);
    s[idx * 6 + 6] = von_mises_stress; // Removed __syncthreads() here
}

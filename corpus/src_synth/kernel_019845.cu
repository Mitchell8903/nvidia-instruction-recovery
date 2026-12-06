// task: Compute nuclear attraction integrals (Gaussian basis, float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1, q1, r1, a1, b1, c1, n1, p2, q2, r2, a2, b2, c2, n2, out
// bounds: p1, q1, r1, a1, b1, c1, n1, p2, q2, r2, a2, b2, c2, n2 are all non-negative integers
// launch: grid stride loop over p1, q1, r1, p2, q2, r2 with block size (32, 1, 1)
extern "C" __global__ void kernel_entry(float *p1, float *q1, float *r1, float a1, float b1, float c1, int n1,
                                        float *p2, float *q2, float *r2, float a2, float b2, float c2, int n2,
                                        float *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n1 * n2) return;

    long long idx1 = i / n2;
    long long idx2 = i % n2;

    // Bounds check
    if (idx1 >= n1 || idx2 >= n2) return;

    float x1 = p1[idx1];
    float y1 = q1[idx1];
    float z1 = r1[idx1];
    float x2 = p2[idx2];
    float y2 = q2[idx2];
    float z2 = r2[idx2];

    // Distance squared
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float dist_sq = dx * dx + dy * dy + dz * dz;

    if (threadIdx.x % 2 == 0) {
        // Nuclear attraction integral (simplified version)
        float result = a1 * b2 / dist_sq;

        // Write output
        out[i] = result;
    }

    __syncthreads();  // Barrier-divergence bug: only even threads reach the barrier
}

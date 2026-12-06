// task: Calculate ERIs using PRISM algorithm, exploiting angular momentum symmetries, float.
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1, q1, r1, s1: coordinates of the first atom (3 floats each)
//         p2, q2, r2, s2: coordinates of the second atom (3 floats each)
//         p3, q3, r3, s3: coordinates of the third atom (3 floats each)
//         p4, q4, r4, s4: coordinates of the fourth atom (3 floats each)
//         eri: output buffer for the ERI (float)
// bounds: atoms are centered at the origin; no negative coordinates
// launch: 1 thread per ERI

extern "C" __global__ void kernel_entry(float p1, float q1, float r1, float s1,
                                        float p2, float q2, float r2, float s2,
                                        float p3, float q3, float r3, float s3,
                                        float p4, float q4, float r4, float s4,
                                        float* eri) {
    // Calculate distances
    const float d12 = sqrtf((p2 - p1)*(p2 - p1) + (q2 - q1)*(q2 - q1) + (r2 - r1)*(r2 - r1));
    const float d13 = sqrtf((p3 - p1)*(p3 - p1) + (q3 - q1)*(q3 - q1) + (r3 - r1)*(r3 - r1));
    const float d14 = sqrtf((p4 - p1)*(p4 - p1) + (q4 - q1)*(q4 - q1) + (r4 - r1)*(r4 - r1));
    const float d23 = sqrtf((p3 - p2)*(p3 - p2) + (q3 - q2)*(q3 - q2) + (r3 - r2)*(r3 - r2));
    const float d24 = sqrtf((p4 - p2)*(p4 - p2) + (q4 - q2)*(q4 - q2) + (r4 - r2)*(r4 - r2));
    const float d34 = sqrtf((p4 - p3)*(p4 - p3) + (q4 - q3)*(q4 - q3) + (r4 - r3)*(r4 - r3));

    // Calculate ERI using PRISM algorithm
    *eri = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                for (int l = 0; l < 3; ++l) {
                    // Apply angular momentum symmetries
                    const float term = expf(-(p1*p1 + q1*q1 + r1*r1)*(d12*d12));
                    *eri += term;
                }
            }
        }
    }

    __syncthreads();
}

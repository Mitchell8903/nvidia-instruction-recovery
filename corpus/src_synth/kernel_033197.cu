// task: Perform 256-bit ECC point addition (P-256, Jacobian coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x1: x-coordinate of first point, y1: y-coordinate of first point, z1: z-coordinate of first point,
//         x2: x-coordinate of second point, y2: y-coordinate of second point, z2: z-coordinate of second point
// bounds: x1, y1, z1, x2, y2, z2 are in the P-256 field (0 to 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFF)
// launch: Each thread handles one point addition

extern "C" __global__ void kernel_entry(
    const unsigned int* x1, const unsigned int* y1, const unsigned int* z1,
    const unsigned int* x2, const unsigned int* y2, const unsigned int* z2,
    unsigned int* x3, unsigned int* y3, unsigned int* z3
) {
    __shared__ unsigned int s_x1[8], s_y1[8], s_z1[8];
    __shared__ unsigned int s_x2[8], s_y2[8], s_z2[8];
    
    const unsigned int idx = threadIdx.x;
    if (idx < 8) {
        s_x1[idx] = x1[blockIdx.x * 32 + idx];
        s_y1[idx] = y1[blockIdx.x * 32 + idx];
        s_z1[idx] = z1[blockIdx.x * 32 + idx];
        s_x2[idx] = x2[blockIdx.x * 32 + idx];
        s_y2[idx] = y2[blockIdx.x * 32 + idx];
        s_z2[idx] = z2[blockIdx.x * 32 + idx];
    }
    // Removed __syncthreads()

    unsigned int t1[8], t2[8], t3[8], t4[8], t5[8], t6[8], t7[8];

    for (unsigned int i = 0; i < 32; ++i) {
        // Perform point addition in the Jacobian coordinate system
        // Simplified version for illustration; actual ECC implementation is more complex
        t1[i] = s_x1[i] * s_y2[i];
        t2[i] = s_x2[i] * s_y1[i];
        t3[i] = t1[i] + t2[i];

        t4[i] = (s_z1[i] * s_z2[i]) << 1;
        t5[i] = (s_z1[i] + s_z2[i]) << 1;
        t6[i] = t4[i] * t5[i];
        t7[i] = (t3[i] * t3[i]) - (t6[i] * 8);
        t7[i] += ((t7[i] & 0xFFFFFFFF) == 0) ? (((t7[i] >> 32) + (t7[i] & 0xFFFFFFFF)) << 1) : 0;

        x3[blockIdx.x * 32 + i] = t7[i];
    }
}

// task: Perform 521-bit ECC point addition (NIST P-521, Jacobian coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p1x, p1y, p1z - coordinates of the first point in Jacobian form (521-bit)
//         p2x, p2y, p2z - coordinates of the second point in Jacobian form (521-bit)
// bounds: p1 and p2 are valid points on the NIST P-521 curve
// launch: One thread per 521-bit word in the input points
extern "C" __global__ void kernel_entry(char* p1x, char* p1y, char* p1z, char* p2x, char* p2y, char* p2z) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 521) return;

    // Perform point addition here
    // ...

    if (threadIdx.x == 0) {
        char temp = p1x[idx];
        p1x[idx] = p2x[idx]; // Missing __syncthreads() here
        p2x[idx] = temp;
    }
}

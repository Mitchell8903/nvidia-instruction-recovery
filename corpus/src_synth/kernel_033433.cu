// task: Perform 521-bit ECC point doubling (NIST P-521, Edwards curve, affine coordinates, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* p_x, short* p_y, int* p_z,
    const char* q_x, const short* q_y, const int* q_z)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 521) return;

    // Load inputs
    char x = p_x[idx];
    short y = p_y[idx];
    int z = p_z[idx];

    const char qx = q_x[idx];
    const short qy = q_y[idx];
    const int qz = q_z[idx];

    // Point doubling formula for Edwards curve
    char x1 = (x * qy) % 521;
    short y1 = (y * qz) % 521;
    int z1 = (x + y) % 521;

    // Store results without synchronization
    p_x[idx] = x1; // WAR: Missing __syncthreads() here
    p_y[idx] = y1;
    p_z[idx] = z1;
}

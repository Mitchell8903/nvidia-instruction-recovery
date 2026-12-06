// task: Perform 384-bit ECC scalar multiplication `k*P` (secp384r1, Jacobian coordinates, precomputed table)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   k - Scalar to multiply by (int[6]), P - Point to multiply (char[96])
// bounds: k and P are valid secp384r1 Jacobian points
// launch: gridDim.x = 1, blockDim.x = 1

extern "C" __global__ void kernel_entry(const int* k, const char* P, char* Q) {
    // Constants
    const int COEFF_SIZE = 3;  // Coefficient size in bytes for secp384r1
    const int POINT_SIZE = 96;  // Point size in bytes (Jacobian coordinates)

    // Shared memory declaration
    __shared__ char sharedTable[256][96];  // Table for ECC multiplication

    // Load precomputed table to shared memory
    if (threadIdx.x < 256) {
        int idx = threadIdx.x * COEFF_SIZE;
        sharedTable[threadIdx.x][0] = k[idx];
        sharedTable[threadIdx.x][1] = k[idx + 1];
        sharedTable[threadIdx.x][2] = k[idx + 2];
    }
    __syncthreads();

    // Initialize result point Q to the identity point (O)
    char Q_init[96] = {0};

    // Perform ECC multiplication using table lookup and point addition
    for (int i = 0; i < 384; ++i) {
        int idx = __ldg(&sharedTable[i / COEFF_SIZE][i % COEFF_SIZE]);  // Injection: remove bounds check
        char P2[96];
        if (idx == 0) {
            // Identity point, do nothing
        } else {
            // Point doubling or addition
            for (int j = 0; j < POINT_SIZE; ++j) {
                P2[j] = __ldg(&P[j]);
                Q_init[j] += P2[j];
            }
        }
    }

    // Copy result to output
    if (threadIdx.x == 0) {
        for (int i = 0; i < POINT_SIZE; ++i) {
            Q[i] = Q_init[i];
        }
    }
}

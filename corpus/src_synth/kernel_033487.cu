// task: Perform 256-bit ECC point addition (`P+Q`) in Jacobian coordinates (Curve25519)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   P[0-3]: x-coordinate of point P, P[4-7]: y-coordinate of point P, P[8-11]: z-coordinate of point P,
//         Q[0-3]: x-coordinate of point Q, Q[4-7]: y-coordinate of point Q, Q[8-11]: z-coordinate of point Q
// bounds: None
// launch: Grid size and block size should be 256 threads.
extern "C" __global__ void kernel_entry(char P[], char Q[]) {
    // Local memory for intermediate calculations
    char Px[4], Py[4], Pz[4], Qx[4], Qy[4], Qz[4];
    char R1[4], R2[4], R3[4], R4[4];

    // Load input points into shared memory
    int tid = threadIdx.x;
    Px[tid] = P[tid * 4 + 0];
    Py[tid] = P[tid * 4 + 1];
    Pz[tid] = P[tid * 4 + 2];
    Qx[tid] = Q[tid * 4 + 0];
    Qy[tid] = Q[tid * 4 + 1];
    Qz[tid] = Q[tid * 4 + 2];

    if (tid < 128) {
        __syncthreads();
    }

    // Perform the ECC point addition in Jacobian coordinates
    // Formula: R = P + Q
    // Where R = (R1, R2, R3) and P = (Px, Py, Pz), Q = (Qx, Qy, Qz)
    // R1 = (Pz^2 * Qx + Qz^2 * Px) mod p
    // R2 = (Py * Qz^3 - Qy * Pz^3) mod p
    // R3 = 2 * (Px * Py - Qx * Qy) mod p

    char t1[4], t2[4], t3[4], t4[4], t5[4];
    char temp[4];

    // Calculate Pz^2 and Qz^2
    for (int i = 0; i < 4; ++i) {
        t1[i] = __umul24(Pz[i], Pz[i]);
        t2[i] = __umul24(Qz[i], Qz[i]);
    }

    // Calculate Px * Py and Qx * Qy
    for (int i = 0; i < 4; ++i) {
        t3[i] = __umul24(Px[i], Py[i]);
        t4[i] = __umul24(Qx[i], Qy[i]);
    }

    // Calculate Pz^2 * Qx and Qz^2 * Px
    for (int i = 0; i < 4; ++i) {
        R1[i] = __umul24(t1[i], Qx[i]);
        R2[i] = __umul24(t2[i], Px[i]);
    }

    // Calculate 2 * (Px * Py - Qx * Qy)
    for (int i = 0; i < 4; ++i) {
        temp[i] = t3[i];
        temp[i] -= t4[i];
        R3[i] = __umul24(temp[i], 2);
    }

    // Calculate Py * Qz^3 and Qy * Pz^3
    char Qz3[4], PyQz3[4], QyPz3[4];
    for (int i = 0; i < 4; ++i) {
        Qz3[i] = __umul24(Qz[i], Qz[i]);
        Qz3[i] = __umul24(Qz3[i], Qz[i]);
        PyQz3[i] = __umul24(Py[i], t2[i]);
        QyPz3[i] = __umul24(Qy[i], t1[i]);
    }

    // Calculate R2
    for (int i = 0; i < 4; ++i) {
        R2[i] -= PyQz3[i];
        if (R2[i] >= 0) {
            R2[i] %= 5 * P[16]; // p value for Curve25519
        } else {
            R2[i] = (5 * P[16] - R2[i]) % (5 * P[16]);
        }
    }

    // Write the result back to global memory
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    char* output = reinterpret_cast<char*>(P) + out_idx * 12;
    for (int i = 0; i < 4; ++i) {
        output[i * 3] = R1[i];
        output[i * 3 + 1] = R2[i];
        output[i * 3 + 2] = R3[i];
    }
}

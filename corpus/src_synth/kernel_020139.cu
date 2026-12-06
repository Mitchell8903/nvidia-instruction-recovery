// task: Apply SHAKE constraints for rigid bonds (float, iterative, shared memory for bond list)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dx, dy, dz: displacement vectors of particles
//        bondList: array of bond indices
//        bondLengths: target lengths for bonds
//        nBonds: number of bonds
// bounds: none
// launch: grid-stride loop with 1 block and shared memory

__device__ float calculateSquaredDistance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1);
}

extern "C" __global__ void kernel_entry(float* dx, float* dy, float* dz, int* bondList, float* bondLengths, int nBonds) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    extern __shared__ int sharedBondList[];

    // Load bond indices to shared memory
    if (tid < nBonds) {
        sharedBondList[tid] = bondList[tid];
    }
    __syncthreads();

    for (int b = 0; b < nBonds; b++) {
        int particle1 = sharedBondList[b];
        int particle2 = sharedBondList[b + nBonds];

        float dx_ij = dx[particle1] - dx[particle2];
        float dy_ij = dy[particle1] - dy[particle2];
        float dz_ij = dz[particle1] - dz[particle2];

        float currentLengthSquared = calculateSquaredDistance(dx[particle1], dy[particle1], dz[particle1],
                                                                  dx[particle2], dy[particle2], dz[particle2]);

        float targetLengthSquared = bondLengths[b] * bondLengths[b];

        if (currentLengthSquared != 0) {
            float correctionFactor = sqrt(targetLengthSquared / currentLengthSquared);
            
            // Introduce WAW race by removing atomic operations
            dx[particle1] += correctionFactor * dx_ij;
            dy[particle1] += correctionFactor * dy_ij;
            dz[particle1] += correctionFactor * dz_ij;

            dx[particle2] -= correctionFactor * dx_ij;
            dy[particle2] -= correctionFactor * dy_ij;
            dz[particle2] -= correctionFactor * dz_ij;
        }
    }

    __syncthreads();
}

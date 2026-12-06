// task: MD calculate potential energy contribution from bonded interactions (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: positions of atoms [double*], nAtoms: number of atoms [int], bondData: bond information and parameters [char*]
// bounds: nAtoms > 0, bondData is properly formatted with indices and parameters
// launch: grid size must be at least (nAtoms + blockDim.x - 1) / blockDim.x

__device__ double calculateBondEnergy(double x1, double y1, double z1, double x2, double y2, double z2, double k, double r0) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    double dz = z2 - z1;
    double dist = sqrt(dx * dx + dy * dy + dz * dz);
    return 0.5 * k * (dist - r0) * (dist - r0);
}

extern "C" __global__ void kernel_entry(double* x, int nAtoms, char* bondData) {
    long long atomIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomIdx >= nAtoms) return;

    double energy = 0.0;
    for (int i = 0; i < 1024; ++i) { // Maximum number of bonds per atom
        char* bondInfo = bondData + i * 3;
        int bondType = bondInfo[0];
        if (bondType == 0) break; // End of bonds for this atom

        int atom2Idx = *(int*)(bondInfo + 1);
        double k = *(double*)(bondInfo + 5);
        double r0 = *(double*)(bondInfo + 9);

        double x1, y1, z1, x2, y2, z2;
        if (atomIdx < atom2Idx) {
            x1 = x[atomIdx * 3];
            y1 = x[atomIdx * 3 + 1];
            z1 = x[atomIdx * 3 + 2];
            x2 = x[atom2Idx * 3];
            y2 = x[atom2Idx * 3 + 1];
            z2 = x[atom2Idx * 3 + 2];
        } else {
            x1 = x[atom2Idx * 3];
            y1 = x[atom2Idx * 3 + 1];
            z1 = x[atom2Idx * 3 + 2];
            x2 = x[atomIdx * 3];
            y2 = x[atomIdx * 3 + 1];
            z2 = x[atomIdx * 3 + 2];
        }

        energy += calculateBondEnergy(x1, y1, z1, x2, y2, z2, k, r0);
    }

    __shared__ double threadEnergy[512];
    int tid = threadIdx.x;
    threadEnergy[tid] = energy;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            threadEnergy[tid] += threadEnergy[tid + s];
        }
    }

    if (tid == 0) {
        atomicAdd((double*)x, threadEnergy[0]);
    }
}

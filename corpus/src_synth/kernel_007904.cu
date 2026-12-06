// task: Calculate `double` precision pressure using a different equation of state for each particle type
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pType: int* - array of particle types, pRho: double* - array of densities, pPres: double* - array to store pressures, nParticles: int - number of particles
// bounds: 0 <= pType[i] < numEosTypes, pRho[i] > 0 for all i, 1 <= nParticles <= grid size
// launch: 1D block and grid with at least nParticles threads

__device__ double calculatePressure(int particleType, double density) {
    if (particleType == 0) { // EOS type 0
        return 3.5 * density * density;
    } else if (particleType == 1) { // EOS type 1
        return 2.0 * density * density * density;
    } else {
        return 0.0; // Default pressure for unknown types
    }
}

extern "C" __global__ void kernel_entry(int* pType, double* pRho, double* pPres, int nParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nParticles) {
        int particleType = pType[idx];
        double density = pRho[idx]; // Read
        double pressure = calculatePressure(particleType, density);
        pPres[idx] = pressure; // Write
    }
}

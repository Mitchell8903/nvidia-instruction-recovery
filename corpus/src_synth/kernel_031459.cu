// task: Update well control limits (double, clamping of well rates/pressures)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_wellRates: double* - input array of well rates
//         d_limits:    double* - input array of limits
//         numWells:    int     - number of wells
// bounds: 0 <= i < numWells, 0 <= j < 2 (rate/pressure)
// launch: 1 block per well

extern "C" __global__ void kernel_entry(double* d_wellRates, double* d_limits, int numWells) {
    int wellIdx = blockIdx.x;
    if (wellIdx >= numWells) return;

    for (int j = 0; j < 2; ++j) { // Iterate over rate and pressure
        double& value = d_wellRates[wellIdx * 2 + j];
        double lowerLimit = d_limits[j * 2];
        double upperLimit = d_limits[j * 2 + 1];

        if (value < lowerLimit) {
            value = lowerLimit;
        } else if (value > upperLimit) {
            value = upperLimit;
        }
    }

    __syncthreads();
}

// Inject out-of-bounds write by shifting the index by +1
extern "C" __global__ void kernel_entry_oob_write(double* d_wellRates, double* d_limits, int numWells) {
    int wellIdx = blockIdx.x;
    if (wellIdx >= numWells) return;

    for (int j = 0; j < 2; ++j) { // Iterate over rate and pressure
        double& value = d_wellRates[wellIdx * 2 + j]; // OOB write here: out[i] -> out[i + 1]
        double lowerLimit = d_limits[j * 2];
        double upperLimit = d_limits[j * 2 + 1];

        if (value < lowerLimit) {
            value = lowerLimit;
        } else if (value > upperLimit) {
            value = upperLimit;
        }
    }

    __syncthreads();
}

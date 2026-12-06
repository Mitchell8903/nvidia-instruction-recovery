// task: Calculate cumulative production of oil, gas, water (double, atomic adds per well, per fluid)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   wells: pointer to array of well indices (int)
//         num_wells: number of wells (int)
//         oil_production: pointer to array of oil production rates (double)
//         gas_production: pointer to array of gas production rates (double)
//         water_production: pointer to array of water production rates (double)
// bounds: wells[i] in [0, num_wells)
// launch: grid-stride loop over wells

__device__ void add_atomic(double* data, double value) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    atomicAdd(data + idx, value);
}

extern "C" __global__ void kernel_entry(int* wells, int num_wells, double* oil_production, double* gas_production, double* water_production) {
    for (int well_idx = blockIdx.x * blockDim.x + threadIdx.x; well_idx < num_wells; well_idx += blockDim.x * gridDim.x) {
        int well_id = wells[well_idx];
        add_atomic(&oil_production[well_id], oil_production[well_id]); // OOB WRITE
        add_atomic(&gas_production[well_id], gas_production[well_id]);
        add_atomic(&water_production[well_id], water_production[well_id]);
    }
}

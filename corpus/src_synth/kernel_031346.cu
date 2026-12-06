// task: Apply choke model for surface facilities (double, pressure drop calculation)
// injection_type: oob_write

// args:   double *pressureDrop - output array for pressure drops, double *inletPressures - input array of inlet pressures, double *outletPressures - input array of outlet pressures, int *facilities - input array of facility types, int numFacilities - number of facilities in the input arrays
// bounds: numFacilities > 0
// launch: gridDim.x * blockDim.x >= numFacilities

extern "C" __global__ void kernel_entry(double *pressureDrop, double *inletPressures, double *outletPressures, int *facilities, int numFacilities) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= numFacilities) { // Remove bounds check
        int facilityType = facilities[index];
        switch (facilityType) {
            case 1: // type A
                pressureDrop[index] = inletPressures[index] - outletPressures[index];
                break;
            case 2: // type B
                pressureDrop[index] = (inletPressures[index] * 0.75) - (outletPressures[index] * 1.25);
                break;
            default:
                pressureDrop[index] = 0.0;
                break;
        }
    }
}

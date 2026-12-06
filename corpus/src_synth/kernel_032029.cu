// task: Update vehicle states using sparse matrices for road connectivity (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vehicleStates [out] - updated vehicle states
//         roadConnectivity [in] - sparse matrix representing road connections
// bounds: gridDimX * blockDimX must be greater than or equal to the number of vehicles
// launch: 1D grid with block size equal to the number of vehicles

__device__ void applyRoadConnection(int* vehicleStates, const int* roadConnectivity, int idx) {
    if (idx >= gridDim.x * blockDim.x) return;

    int fromVehicle = idx;
    int toVehicle = roadConnectivity[fromVehicle];

    // Out-of-bounds read vulnerability
    vehicleStates[toVehicle + 1] += vehicleStates[fromVehicle];
}

extern "C" __global__ void kernel_entry(int* vehicleStates, const int* roadConnectivity) {
    applyRoadConnection(vehicleStates, roadConnectivity, threadIdx.x + blockIdx.x * blockDim.x);
}

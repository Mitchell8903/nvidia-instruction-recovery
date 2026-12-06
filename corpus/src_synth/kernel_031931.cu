// task: Calculate vehicle route choices based on real-time data (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   routeData: input float array of real-time data, routes: output char array indicating best routes
// bounds: routeData must be at least (gridDim.x * blockDim.x) elements long, routes must be at least (gridDim.x * blockDim.x) elements long
// launch: any grid and block size
extern "C" __global__ void kernel_entry(float* routeData, char* routes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check
    // if (idx >= blockDim.x * gridDim.x) return;

    // Example operation: assign a dummy value based on real-time data
    float data = routeData[idx];  // Out-of-bounds read here when idx == blockDim.x * gridDim.x
    char routeChoice = data > 0.5f ? 'A' : 'B';
    routes[idx] = routeChoice;
}

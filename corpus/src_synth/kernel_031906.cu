// task: Determine optimal departure times for vehicles (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* departures - output array of departure times
// bounds: int n_vehicles - number of vehicles, max 1024
// launch: grid-stride loop with blockDim.x = 32 and ceil(n_vehicles / blockDim.x)
extern "C" __global__ void kernel_entry(float* departures, int n_vehicles) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Out-of-bounds read vulnerability: remove the bounds check
    float value = departures[idx]; // idx can be equal to n_vehicles

    // Example operation: set departure times to a simple formula
    departures[idx] = static_cast<float>(idx * 10.5f);
}

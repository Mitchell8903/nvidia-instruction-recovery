// task: Calculate atmospheric virtual temperature for `double` moist air.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Td: dry bulb temperature in Celsius (double*), 
//         Tw: wet bulb temperature in Celsius (double*),
//         p:  atmospheric pressure in hPa (double*),
// bounds: Td, Tw, p are valid pointers to arrays of size n.
// launch: Kernel should be launched with a grid of at least 1 block and multiple threads.

__device__ double calculateVirtualTemperature(double td, double tw) {
    const double celsiusToKelvin = 273.15;
    return td * (1 + (0.611 * exp((17.27 * td / (td + 237.3)) - (17.27 * tw / (tw + 237.3)))) / (celsiusToKelvin + td));
}

extern "C" __global__ void kernel_entry(double* Td, double* Tw, double* p, double* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double td = Td[idx];
    double tw = Tw[idx];
    double vTemp = calculateVirtualTemperature(td, tw);

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    output[idx] = vTemp;
}

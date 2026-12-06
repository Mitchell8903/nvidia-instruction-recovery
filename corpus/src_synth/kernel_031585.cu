// task: Generator mechanical power calculation (from speed and governor output, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double speed - RPM of the generator
//         double governor_output - Governor output as a percentage
// bounds: speed >= 0, governor_output >= 0 and <= 100
// launch: grid-stride loop, one block per thread

__device__ __forceinline__ double power_calculation(double speed, double governor_output) {
    // Example formula for power calculation: Power = Speed * Governor Output
    return speed * (governor_output / 100.0);
}

extern "C" __global__ void kernel_entry(const double* speeds, const double* governor_outputs, double* results, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Bounds check
    if (speeds[idx] < 0 || governor_outputs[idx] < 0 || governor_outputs[idx] > 100) {
        results[idx] = -1.0; // Error indicator
        return;
    }

    // Calculate power
    double p = power_calculation(speeds[idx], governor_outputs[idx]);
    __syncthreads(); // Remove this barrier to introduce a raw race
    results[idx] = p;
}

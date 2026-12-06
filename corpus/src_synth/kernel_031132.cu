// task: Velocity analysis (CDP gather semblance calculation), double precision, output velocity spectrum
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: Input seismic data in global memory
// bounds: gridDim.x * blockDim.x is the number of time samples
// launch: Launch with a 1D block configuration
extern "C" __global__ void kernel_entry(const double* input_data, double* output_velocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        double velocity_spectrum = 0.0;
        
        // Example operation: calculate the velocity spectrum
        for (long long i = 0; i < 16; ++i) {
            velocity_spectrum += input_data[idx + i] * input_data[idx + i];
        }
        
        __syncthreads(); // Remove this barrier to introduce WAR race
        
        output_velocity[idx] = velocity_spectrum;
    }
}

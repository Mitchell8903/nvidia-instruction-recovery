// task: Sample playback with fractional sample indices using cubic spline interpolation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   samples - pointer to input samples (float)
// bounds: samples must be at least 4 elements long, grid size times block size must not exceed number of samples
// launch: gridDim.x * blockDim.x must be >= 4
extern "C" __global__ void kernel_entry(double* output, const float* samples, double index) {
    // Calculate the local index within the thread block
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Ensure we do not exceed the bounds of the input array
    if (tid < 4 || tid >= gridDim.x * blockDim.x) return;

    // Interpolate using cubic spline
    double x0 = samples[tid - 2];
    double x1 = samples[tid - 1];
    double x2 = samples[tid]; // Out-of-bounds read here
    double x3 = samples[tid + 1];

    double h = index - (tid - 2);
    double a = ((x3 - x2) - (x1 - x0)) / 6.0;
    double b = ((x2 - x1) - (x0 - x3)) / 2.0;
    double c = (x1 - x0);

    *output = x2 + h * (h * (a * h + b) + c);
}

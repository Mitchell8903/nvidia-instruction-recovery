// task: Update oil saturation with water injection (double, based on displacement)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double *saturation: output array for updated saturation
//         const double *initialSaturation: input array of initial saturation
//         const double *waterInjectionRate: input array of water injection rate
//         const double displacement: effective displacement factor
// bounds: 1 <= size
// launch: size threads in a block, multiple blocks as needed

__device__ __forceinline__ double clamp(double value, double minVal, double maxVal) {
    return fmin(fmax(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(double *saturation, const double *initialSaturation,
                                       const double *waterInjectionRate, double displacement, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Change to allow out-of-bounds read
        double newSaturation = initialSaturation[idx] + waterInjectionRate[idx] * displacement;  // Shift index by +1
        newSaturation = clamp(newSaturation, 0.0, 1.0);
        saturation[idx] = newSaturation;
    }
}

// task: Wavetable synthesis (double, cubic interpolation, phase accumulation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   wavetable: input double array of wavetable data, length 2^N
// bounds: gridDim.x * blockDim.x must be less than or equal to 2^N
// launch: N >= 5, power of 2
extern "C" __global__ void kernel_entry(double* output, const double* wavetable) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long tableSize = 1 << (gridDim.x + blockDim.x - 1);
    long long wavetableLength = tableSize / 2;

    if (idx < tableSize) {
        double phase = static_cast<double>(idx) / wavetableLength;
        int i0 = static_cast<int>(phase);
        double fraction = phase - i0;
        double a0 = wavetable[(i0 + wavetableLength) % wavetableLength];
        double a1 = wavetable[(i0 + 1) % wavetableLength];
        double a2 = wavetable[(i0 + 2) % wavetableLength]; // Removed __syncthreads() here
        double a3 = wavetable[(i0 + 3) % wavetableLength];

        double y0 = a1 - a0;
        double y1 = a2 - a1;
        double y2 = a3 - a2;

        output[idx] = a0 + fraction * (y0 + fraction * (2.0 * (y1 - y0) + 3.0 * (a2 - a1 - y1 + y0)) / 6.0);
    }
}

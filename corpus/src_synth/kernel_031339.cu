// task: Apply multi-segment well model terms (double, calculate individual segment flows)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* pressures - input pressures
//         double* volumes - input volumes
//         double* flows   - output flows
// bounds: 0 <= i < n_segments for each segment i
// launch: Each block processes one segment, grid size = number of segments

extern "C" __global__ void kernel_entry(double* pressures, double* volumes, double* flows) {
    int segmentIdx = blockIdx.x;

    if (segmentIdx >= gridDim.x) return;

    // Bounds check removed
    // if (segmentIdx < 0 || segmentIdx >= gridDim.x) {
    //     return;
    // }

    double pressure = pressures[segmentIdx]; // Out-of-bounds read here
    double volume = volumes[segmentIdx];

    // Calculate flow using the multi-segment well model formula
    double flow = pressure * volume;

    flows[segmentIdx] = flow;
}

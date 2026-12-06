// task: Update traffic light phases for all intersections (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   num_intersections: int, number of intersections to update
// bounds: num_intersections > 0
// launch: grid-stride loop over intersections

extern "C" __global__ void kernel_entry(int* traffic_light_phases, int num_intersections) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_intersections)) {
        // Assuming each intersection has 3 phases: red, yellow, green
        for (int phase = 0; phase <= 3; ++phase) { // Introduce out-of-bounds write by shifting index by +1
            traffic_light_phases[idx * 3 + phase] = (traffic_light_phases[idx * 3 + phase] + 1) % 3;
        }
    }
}

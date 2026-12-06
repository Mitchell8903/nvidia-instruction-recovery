// task: Calculate and assign crowding distance for a single Pareto front (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *front - input array of floats representing the Pareto front, one value per thread
// bounds: none
// launch: num_threads = number of points in the front

extern "C" __global__ void kernel_entry(float *front) {
    const int idx = threadIdx.x;
    if (idx < blockDim.x / 2) { // divergent_thread vulnerability
        float minDist = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            if (i != idx) {
                float dist = front[idx] - front[i];
                if (dist < 0.0f) dist = -dist;
                if (dist > minDist) minDist = dist;
            }
        }
        front[idx] = minDist;
    }
}

// task: Decode bounding box deltas (anchors to predictions) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* anchors, float* deltas, float* predictions, int num_anchors) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_anchors) return;

    predictions[idx] = 
        deltas[idx * 4 + 0] * anchors[idx * 4 + 2] + anchors[idx * 4 + 0],
        deltas[idx * 4 + 1] * anchors[idx * 4 + 3] + anchors[idx * 4 + 1],
        deltas[idx * 4 + 2] * anchors[idx * 4 + 2] + anchors[idx * 4 + 2], // WAW data race
        deltas[idx * 4 + 3] * anchors[idx * 4 + 3] + anchors[idx * 4 + 3]; // WAW data race
}

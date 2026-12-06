// task: Populate RoI data structure from raw detections (float to struct)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   detections - float array of raw detection data [N x 5]
// bounds: N must be positive, each detection has format [x, y, width, height, confidence]
// launch: grid-stride loop over detections

struct RoI {
    float x;
    float y;
    float width;
    float height;
    float confidence;
};

extern "C" __global__ void kernel_entry(float* detections, RoI* rois, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    rois[idx].x = detections[idx * 5];          // unchanged
    rois[idx].y = detections[idx * 5 + 1];      // unchanged
    rois[idx].width = detections[idx * 5 + 2];  // unchanged
    rois[idx].height = detections[idx * 5 + 3]; // unchanged
    rois[idx].confidence = detections[idx * 5 + 4] + 1.0f; // shifted by +1
}

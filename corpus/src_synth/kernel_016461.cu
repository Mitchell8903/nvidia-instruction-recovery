// task: Evaluate agent emotional state based on recent events (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* eventLog - pointer to array of recent events
// bounds: eventLog is at least gridDim.x * blockDim.x elements long
// launch: one thread per event

__device__ float evaluateEmotion(int event) {
    if (event == 1) return 0.2f; // Positive event
    else if (event == -1) return -0.3f; // Negative event
    else return 0.0f; // Neutral event
}

extern "C" __global__ void kernel_entry(int* eventLog, float* emotionScores) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    int event = eventLog[idx];
    float score = evaluateEmotion(event);
    emotionScores[idx + 1] = score; // Out-of-bounds write
}

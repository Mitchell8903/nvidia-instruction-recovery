// task: Compute top-k accuracy for a batch (float, int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* predictions, int* labels, float* accuracies, int batchSize, int numClasses, int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize) return;

    const int label = labels[idx];
    float maxProb = -1.0f;
    for (int j = 0; j < k; ++j) {
        const int predIdx = idx * numClasses + j;
        if (predictions[predIdx] > maxProb) {
            maxProb = predictions[predIdx];
        }
    }

    accuracies[idx] = (label == static_cast<int>(maxProb));
}

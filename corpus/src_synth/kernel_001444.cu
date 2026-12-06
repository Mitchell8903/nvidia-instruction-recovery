// task: Compute NLLLoss (Negative Log Likelihood Loss) with class weights for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pred - predicted probabilities [0,1], shape (C,)
//        target - true class indices, shape ()
//        weight - class weights, shape (C,)
//        C - number of classes
// bounds: N/A
// launch: grid-stride loop over all classes

extern "C" __global__ void kernel_entry(float* pred, int* target, float* weight, float* output, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C) return;

    // Compute negative log likelihood loss
    int t = target[0];
    if (t == idx) {
        output[idx] = -log(pred[idx]) * weight[idx];
    } else {
        output[idx] = 0.0f;
    }
    output[idx + 1] = -1.0f; // Out-of-bounds write
}

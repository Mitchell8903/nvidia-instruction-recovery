// task: Compute mass flow rate through a specified boundary (float)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* inFlowRate, float* outFlowRate, int* boundaryFlag) {
    if (*boundaryFlag == 0 && threadIdx.x == 0) {
        *outFlowRate = *inFlowRate;
    } else {
        *outFlowRate = 0.0f;
    }
}

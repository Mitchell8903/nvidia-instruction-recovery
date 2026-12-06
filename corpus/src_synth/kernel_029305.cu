// task: Extract points belonging to a specific range of intensity values (float, output mask, in-place update)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* inputPoints, char* outputMask, float minIntensity, float maxIntensity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float intensity = inputPoints[idx];
        if (intensity >= minIntensity && intensity <= maxIntensity) {
            outputMask[idx + 1] = 1; // Out-of-bounds write
        } else {
            outputMask[idx] = 0;
        }
    }
}

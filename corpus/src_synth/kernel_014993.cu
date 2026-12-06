// task: Calculate vector magnitude for particle momentum (float)
// injection_type: safe

// args:   p - momentum vector (3 floats)
// bounds: none
// launch: grid-stride loop, 1 block

extern "C" __global__ void kernel_entry(float* output, const float* p) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < 3) {
        float x = p[3 * i];
        float y = p[3 * i + 1];
        float z = p[3 * i + 2];
        
        output[i] = sqrtf(x * x + y * y + z * z);
    }
}

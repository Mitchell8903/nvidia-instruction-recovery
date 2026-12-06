// task: Calculate vertical differences for 17x16 float image for a 16x16 dHash
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* inputImage, float* outputHash) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 256 && y < 256) {
        int index = y * 256 + x;
        float diff = inputImage[index] - inputImage[index + 1]; // OOB read here
        outputHash[(y >> 4) * 16 + (x >> 4)] += diff;
    }
}
